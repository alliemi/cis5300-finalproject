#!/usr/bin/env python3
"""Analyze existing config.json and metrics.jsonl files; never run training."""

import argparse
import csv
import json
import math
from pathlib import Path

# Ignore output/runtime flags when matching curriculum-on/off experiments.
INFRA_ARGS = {"out", "device", "compile", "kernel", "no_final_eval", "log_every", "eval_max_tokens"}


def load_run(path, name=None):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    if not isinstance(config.get("args"), dict) or "attention" not in config["args"]:
        raise ValueError(f"{path}/config.json: missing args.attention")
    lines = [line for line in (path / "metrics.jsonl").read_text().splitlines() if line.strip()]
    records, warnings = {}, []
    for i, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                warnings.append(f"{name or path.name}: ignored an incomplete final metrics line.")
                continue
            raise ValueError(f"{path}/metrics.jsonl: invalid JSON before the final line")
        if not isinstance(row, dict):
            raise ValueError(f"{path}/metrics.jsonl: expected an object")
        if row.get("type") not in ("train", "eval"):
            continue
        if type(row.get("step")) is not int or row["step"] < 0:
            raise ValueError(f"{path}: invalid training step")
        for key in ("loss", "tokens", "tok_per_s", "all", "training_seconds"):
            value = row.get(key)
            if value is not None and (type(value) not in (int, float) or not math.isfinite(value) or value < 0):
                raise ValueError(f"{path}: invalid {key}")
        if row["type"] == "eval" and (row.get("all") is None or row["all"] > 1):
            raise ValueError(f"{path}: invalid dev accuracy")
        records[row["type"], row["step"]] = row  # Resumed logs can repeat steps.
    train = sorted((r for r in records.values() if r["type"] == "train"), key=lambda r: r["step"])
    evaluations = sorted((r for r in records.values() if r["type"] == "eval"), key=lambda r: r["step"])

    previous_tokens, elapsed = 0, 0.0
    for row in train:
        tokens, rate = row.get("tokens"), row.get("tok_per_s", 0)
        if tokens is not None and tokens < previous_tokens:
            raise ValueError(f"{path}: cumulative tokens decrease")
        if row.get("timing_complete") is False:
            elapsed, source = None, "unavailable"
        elif row.get("training_seconds") is not None:
            elapsed, source = row["training_seconds"], "measured"
        elif elapsed is not None and tokens is not None and rate and rate > 0:
            elapsed += (tokens - previous_tokens) / rate
            source = "estimated"
        else:
            elapsed, source = None, "unavailable"
        row.update(training_seconds=elapsed, timing_source=source)
        if tokens is not None:
            previous_tokens = tokens

    by_step = {row["step"]: row for row in train}
    for row in evaluations:
        matching = by_step.get(row["step"], {})
        row.setdefault("tokens", matching.get("tokens"))
        if row.get("timing_complete") is False:
            row.update(training_seconds=None, timing_source="unavailable")
        elif row.get("training_seconds") is not None:
            row["timing_source"] = "measured"
        else:
            row.update(training_seconds=matching.get("training_seconds"),
                       timing_source=matching.get("timing_source", "unavailable"))
    return {"name": name or path.name, "config": config, "train": train,
            "evaluations": evaluations, "warnings": warnings}


def summarize_run(run, target):
    args = run["config"]["args"]
    last = run["train"][-1] if run["train"] else {}
    final = run["evaluations"][-1] if run["evaluations"] else {}
    best = max(run["evaluations"], key=lambda r: r["all"], default={})
    reached = next((r for r in run["evaluations"] if r["all"] >= target), {})
    tokens, seconds = last.get("tokens"), last.get("training_seconds")
    return {"run": run["name"], "attention": args["attention"], "seed": args.get("seed", 0),
            "curriculum_steps": args.get("curriculum_steps", 0), "num_params": run["config"].get("num_params"),
            "last_step": max(last.get("step", 0), final.get("step", 0)), "budget_steps": args.get("steps"),
            "complete": bool(final and final["step"] == args.get("steps")),
            "best_dev_accuracy": best.get("all"), "best_dev_step": best.get("step"),
            "last_dev_accuracy": final.get("all"), "tokens": tokens, "training_seconds": seconds,
            "timing_source": last.get("timing_source", "unavailable"),
            "tokens_per_second": tokens / seconds if tokens is not None and seconds else None,
            "target_accuracy": target, "target_reached": bool(reached), "target_step": reached.get("step"),
            "target_tokens": reached.get("tokens"), "target_training_seconds": reached.get("training_seconds"),
            "target_timing_source": reached.get("timing_source", "unavailable")}


def settings_key(run):
    config = run["config"]
    # Older configs omit these defaults; missing short_conv means it was off.
    args = {"seed": 0, "short_conv": 0, **config["args"]}
    args = {key: value for key, value in args.items() if key not in INFRA_ARGS | {"curriculum_steps"}}
    model = {"short_conv": 0, **config.get("model", {})}
    model.pop("kernel", None)  # Legacy execution-backend selector, not a model dimension.
    if args["attention"] in ("softmax", "linear"):
        # Old configs included options used only by Gated DeltaNet/KDA.
        for key in ("conv_size", "expand_v", "kernel"):
            args.pop(key, None)
            model.pop(key, None)
    # Training flags/model fields are scalar. Tuple keys also equate 4 and 4.0.
    return tuple(sorted(args.items())), tuple(sorted(model.items()))


def curriculum_comparisons(runs, summaries, target):
    groups, pairs, warnings = {}, [], []
    for run in runs:
        groups.setdefault(settings_key(run), []).append(run)
    for members in groups.values():
        controls = [r for r in members if r["config"]["args"].get("curriculum_steps", 0) == 0]
        treatments = [r for r in members if r["config"]["args"].get("curriculum_steps", 0) > 0]
        if not controls or not treatments:
            continue
        schedules = [r["config"]["args"]["curriculum_steps"] for r in treatments]
        if len(controls) != 1 or len(set(schedules)) != len(schedules):
            warnings.append("Duplicate curriculum controls/schedules; select a narrower --runs-dir.")
            continue
        off = summaries[controls[0]["name"]]
        for run in treatments:
            on = summaries[run["name"]]
            complete = off["complete"] and on["complete"]
            if not complete:
                status, conclusion = "incomplete", "Both runs must finish the same training budget."
            elif off["target_reached"]:
                status = "not_required_at_this_budget"
                conclusion = f"Curriculum was not required to reach {target:.1%} within this budget."
            elif on["target_reached"]:
                status = "only_curriculum_reaches_target"
                conclusion = (f"Only curriculum-on reached {target:.1%} within this budget. "
                              "This supports a benefit for this pair; it does not establish universal necessity.")
            else:
                status = "neither_reaches_target"
                conclusion = f"Neither run reached {target:.1%}; necessity remains undetermined."
            pairs.append({"attention": on["attention"], "seed": on["seed"],
                          "curriculum_steps": on["curriculum_steps"], "budget_steps": on["budget_steps"],
                          "no_curriculum_run": off["run"], "curriculum_run": on["run"],
                          "complete": complete, "no_curriculum_accuracy": off["last_dev_accuracy"],
                          "curriculum_accuracy": on["last_dev_accuracy"],
                          "accuracy_delta": on["last_dev_accuracy"] - off["last_dev_accuracy"] if complete else None,
                          "no_curriculum_target_step": off["target_step"], "curriculum_target_step": on["target_step"],
                          "no_curriculum_tokens": off["tokens"], "curriculum_tokens": on["tokens"],
                          "status": status, "conclusion": conclusion})
    return pairs, warnings


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ["status"])
        writer.writeheader()
        writer.writerows(rows)


def plot_results(runs, efficiency, pairs, out, target):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {run["name"]: plt.get_cmap("tab10")(i % 10) for i, run in enumerate(runs)}
    def save(fig, name):
        fig.tight_layout()
        fig.savefig(out / f"{name}.png", dpi=180, bbox_inches="tight")
        plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for column, (field, label) in enumerate((("step", "Training step"), ("tokens", "Processed tokens (includes padding)"))):
        for run in runs:
            for row, records, metric in ((0, run["train"], "loss"), (1, run["evaluations"], "all")):
                points = [r for r in records if r.get(field) is not None and r.get(metric) is not None]
                if points:
                    axes[row, column].plot([r[field] for r in points], [r[metric] for r in points],
                                           label=run["name"], color=colors[run["name"]])
        for row in range(2):
            axes[row, column].set_xlabel(label)
            axes[row, column].grid(alpha=0.2)
        axes[0, column].set_ylabel("Training answer + EOS loss")
        axes[1, column].set_ylabel("Dev exact-match accuracy")
        axes[1, column].set_ylim(0, 1.02)
        axes[1, column].axhline(target, color="grey", linestyle=":", label=f"{target:.1%} target")
    for ax in axes.flat:
        if ax.get_legend_handles_labels()[1]:
            ax.legend(fontsize=8)
    save(fig, "learning_curves")

    fig, axes = plt.subplots(1, 4, figsize=(18, 5))
    fields = (("tokens_per_second", "Approximate tokens/second"), ("target_step", f"Steps to {target:.1%}"),
              ("target_tokens", f"Tokens to {target:.1%}"), ("target_training_seconds", f"Training seconds to {target:.1%}"))
    for ax, (field, title) in zip(axes, fields):
        for i, row in enumerate(efficiency):
            value = row[field]
            if value is not None:
                source = row["target_timing_source"] if field == "target_training_seconds" else row["timing_source"]
                hatch = "//" if source == "estimated" and field in ("tokens_per_second", "target_training_seconds") else None
                ax.bar(i, value, color=colors[row["run"]], hatch=hatch)
            else:
                label = "unavailable" if field == "tokens_per_second" or row["target_reached"] else "not reached"
                ax.text(i, 0.02, label, transform=ax.get_xaxis_transform(), rotation=90, ha="center", fontsize=8)
        ax.set_xticks(range(len(efficiency)))
        ax.set_xticklabels([r["run"] for r in efficiency], rotation=35, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.grid(axis="y", alpha=0.2)
    fig.suptitle("First observed target crossing; hatched timing bars are estimates.\n"
                 "Compare speed only on matched hardware; hardware is not verified by this analysis.", fontsize=10)
    save(fig, "training_efficiency")

    complete = [pair for pair in pairs if pair["complete"]]
    fig, ax = plt.subplots(figsize=(max(8, len(complete) * 1.5), 5))
    if complete:
        for i, pair in enumerate(complete):
            ax.bar(i - 0.18, pair["no_curriculum_accuracy"], width=0.36, color="tab:blue",
                   label="Curriculum off" if i == 0 else None)
            ax.bar(i + 0.18, pair["curriculum_accuracy"], width=0.36, color="tab:orange",
                   label="Curriculum on" if i == 0 else None)
        ax.set_xticks(range(len(complete)))
        ax.set_xticklabels([f"{p['attention']} / seed {p['seed']}\ncur={p['curriculum_steps']}" for p in complete])
        ax.set(ylabel="Final dev accuracy at matched step budget", ylim=(0, 1.05))
        ax.axhline(target, color="grey", linestyle=":")
        ax.legend()
    else:
        ax.text(0.5, 0.5, "Curriculum necessity: insufficient evidence\n"
                "No completed, matched curriculum-on/off pairs in the existing logs", transform=ax.transAxes, ha="center")
        ax.set_axis_off()
    save(fig, "curriculum_ablation")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--out", type=Path, default=Path("runs/analysis"))
    parser.add_argument("--target-accuracy", type=float, default=0.95)
    parser.add_argument("--no-plots", action="store_true", help="write CSV/JSON only")
    args = parser.parse_args(argv)
    if not 0 < args.target_accuracy <= 1:
        parser.error("--target-accuracy must be in (0, 1]")
    paths = sorted(p.parent for p in args.runs_dir.rglob("metrics.jsonl") if (p.parent / "config.json").is_file())
    if not paths:
        parser.error(f"no runs with config.json and metrics.jsonl under {args.runs_dir}")
    try:
        runs = [load_run(path, str(path.relative_to(args.runs_dir))) for path in paths]
    except (ValueError, KeyError, OSError) as error:
        parser.error(str(error))
    efficiency = [summarize_run(run, args.target_accuracy) for run in runs]
    pairs, warnings = curriculum_comparisons(runs, {r["run"]: r for r in efficiency}, args.target_accuracy)
    complete = [pair for pair in pairs if pair["complete"]]
    assessment = {"status": "assessed_for_matched_runs" if complete else "insufficient_evidence",
                  "conclusion": (f"Assessed {len(complete)} completed pairs; conclusions apply to these seeds and budgets."
                                 if complete else "Curriculum necessity cannot be determined: no completed matched "
                                 "curriculum-on/off pairs are available.")}
    report = {"target_accuracy": args.target_accuracy, "efficiency": efficiency,
              "curriculum_pairs": pairs, "curriculum_assessment": assessment,
              "warnings": warnings + [warning for run in runs for warning in run["warnings"]],
              "notes": ["Steps and tokens come from the logs; tokens include padding and auxiliary queries.",
                        "Estimated seconds sum interval tokens / logged tokens-per-second; logging overhead can bias them.",
                        "Training seconds exclude evaluation when the original logging cadence does so; they are not total job time.",
                        "Hardware/precision is not verified, so throughput is not a controlled architecture speed comparison.",
                        "Targets are first observed dev crossings, without interpolation; unreached targets have no cost."]}
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "efficiency.csv", efficiency)
    write_csv(args.out / "curriculum_pairs.csv", pairs)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    if not args.no_plots:
        plot_results(runs, efficiency, pairs, args.out, args.target_accuracy)
    for row in efficiency:
        print(f"{row['run']}: best dev={row['best_dev_accuracy']}; target step={row['target_step']}; "
              f"timing={row['timing_source']}")
    print("Curriculum:", assessment["conclusion"])
    for pair in pairs:
        print(f"{pair['curriculum_run']} vs {pair['no_curriculum_run']}: {pair['conclusion']}")
    print(f"Analysis written to {args.out}")
    return report


if __name__ == "__main__":
    main()
