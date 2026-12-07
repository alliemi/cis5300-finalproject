#!/usr/bin/env python3
"""Score trained checkpoints on the scaling sets and plot the results.

    python3 generate_scaling.py --out data_scaling
    python run_scaling.py --sets data_scaling --out runs/scaling \
        --checkpoint runs/softmax-cur12k/best.pt --checkpoint runs/linear-cur12k/best.pt

Each checkpoint is named after its run folder (softmax-cur12k, ...); use
NAME=PATH to pick another name. For every model and set this writes the
predictions and score.py's full report under <out>/<model>/, then:

  results.csv        one row per (model, set): accuracy and error rates
  results.md         the same as Markdown tables, ready for the report
  length_sweep.png   accuracy vs context length (project count fixed)
  project_sweep.png  accuracy vs project count (context length fixed)

Finished (model, set) pairs are skipped when rerun, so an interrupted Colab
session can just rerun the same command; --overwrite redoes them.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

from models.data import load_split
from models.inference import load_checkpoint, pick_device, predict_split, write_gold_subset, write_predictions
from score import evaluate

FIELDS = ("model", "attention", "sweep", "set", "context_length", "num_entities", "in_distribution",
          "n", "accuracy", "recall_accuracy", "update_accuracy", "stale_rate", "distractor_rate",
          "other_rate", "chance")


def parse_checkpoint(spec: str):
    if "=" in spec:
        name, path = spec.split("=", 1)
        return name, Path(path)
    path = Path(spec)
    return path.parent.name or path.stem, path


def result_row(model: str, attention: str, s: dict, report: dict) -> dict:
    overall = report["overall"]
    by_task = {r["task"]: r["accuracy"] for r in report["breakdowns"]["task"]}
    return {
        "model": model, "attention": attention, "sweep": s["sweep"], "set": s["name"],
        "context_length": s["context_length"], "num_entities": s["num_entities"],
        "in_distribution": s["in_distribution"], "n": overall["n"],
        "accuracy": round(overall["accuracy"], 4),
        "recall_accuracy": round(by_task.get("recall", float("nan")), 4),
        "update_accuracy": round(by_task.get("update", float("nan")), 4),
        "stale_rate": round(overall["error_rates"]["stale"], 4),
        "distractor_rate": round(overall["error_rates"]["distractor"], 4),
        "other_rate": round(overall["error_rates"]["other"], 4),
        # Guessing the current value of a random project in the context.
        "chance": round(1 / s["num_entities"], 4),
    }


def evaluate_model(name: str, path: Path, sets: list, args, device) -> list:
    model, vocab, ckpt = load_checkpoint(path, device)
    attention = model.cfg.attention
    print(f"\n== {name}: {attention}, step {ckpt.get('step')} ({path})", flush=True)
    rows = []
    for s in sets:
        set_dir = Path(args.sets) / s["name"]
        out_dir = Path(args.out) / name / s["name"]
        scores_path = out_dir / "scores.json"
        if scores_path.exists() and not args.overwrite:
            report = json.loads(scores_path.read_text())
            print(f"  {s['name']:24s} done earlier: acc {report['overall']['accuracy']:.4f}")
            rows.append(result_row(name, attention, s, report))
            continue
        t = time.time()
        split = load_split(set_dir, "dev", vocab, max_examples=args.max_examples, seed=12345)
        preds = predict_split(model, split, vocab, device, args.max_tokens, amp=not args.no_amp)
        pred_path = out_dir / "pred.jsonl"
        write_predictions(pred_path, split, preds)
        gold_path = set_dir / "dev.jsonl"
        if args.max_examples is not None:
            gold_path = out_dir / "gold.jsonl"
            write_gold_subset(set_dir, "dev", split.ids, gold_path)
        report = evaluate(gold_path, pred_path)
        scores_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        row = result_row(name, attention, s, report)
        rows.append(row)
        print(f"  {s['name']:24s} acc {row['accuracy']:.4f}  distractor {row['distractor_rate']:.4f}  "
              f"stale {row['stale_rate']:.4f}  ({time.time() - t:.1f}s)", flush=True)
    return rows


def write_markdown(rows: list, path: Path, train_max: int) -> None:
    models = list(dict.fromkeys(r["model"] for r in rows))
    lines = []
    for sweep, key, title in (("length", "context_length", "Context length"),
                              ("projects", "num_entities", "Projects")):
        sub = [r for r in rows if r["sweep"] == sweep]
        if not sub:
            continue
        fixed = ("projects", sub[0]["num_entities"]) if sweep == "length" else ("tokens", sub[0]["context_length"])
        lines.append(f"### {title} sweep ({fixed[1]} {fixed[0]} fixed)\n")
        lines.append(f"| {title} | " + " | ".join(models) + " |")
        lines.append("|---" * (len(models) + 1) + "|")
        for x in sorted({r[key] for r in sub}):
            cells = []
            for m in models:
                hit = [r for r in sub if r["model"] == m and r[key] == x]
                cells.append(f"{hit[0]['accuracy']:.3f}" if hit else "–")
            label = f"{x}" + (" (OOD)" if sweep == "length" and x > train_max else "")
            lines.append(f"| {label} | " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def plot(rows: list, out: Path, train_max: int) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: skipping plots (pip install matplotlib)")
        return
    models = list(dict.fromkeys(r["model"] for r in rows))
    for sweep, key, xlabel, fname in (
            ("length", "context_length", "Context length (tokens)", "length_sweep.png"),
            ("projects", "num_entities", "Projects in the context", "project_sweep.png")):
        sub = [r for r in rows if r["sweep"] == sweep]
        if not sub:
            continue
        fig, ax = plt.subplots(figsize=(6, 4))
        for m in models:
            pts = sorted((r[key], r["accuracy"]) for r in sub if r["model"] == m)
            if pts:
                ax.plot([p[0] for p in pts], [p[1] for p in pts], marker="o", label=m)
        xs = sorted({r[key] for r in sub})
        if sweep == "length":
            ax.axvline(train_max, color="gray", linestyle=":", linewidth=1)
            if xs[-1] > train_max:
                ax.axvspan(train_max, xs[-1] * 1.1, color="gray", alpha=0.1, label="longer than training")
            ax.set_title(f"Accuracy vs context length ({sub[0]['num_entities']} projects)")
        else:
            ax.plot(xs, [1 / x for x in xs], color="gray", linestyle="--", linewidth=1,
                    label="chance (1 / projects)")
            ax.set_title(f"Accuracy vs project count ({sub[0]['context_length']} tokens)")
        ax.set_xscale("log", base=2)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(x) for x in xs])
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Exact-match accuracy")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / fname, dpi=150)
        plt.close(fig)
        print(f"wrote {out / fname}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", action="append", required=True,
                   help="best.pt of a trained run, or NAME=PATH (repeat for each model)")
    p.add_argument("--sets", default="data_scaling", help="output folder of generate_scaling.py")
    p.add_argument("--out", default="runs/scaling")
    p.add_argument("--only", nargs="+", choices=["length", "projects"], default=None,
                   help="run only these sweeps")
    p.add_argument("--max-examples", type=int, default=None, help="score a subset of each set (smoke tests)")
    p.add_argument("--max-tokens", type=int, default=65536, help="tokens per batch")
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-plots", action="store_true")
    p.add_argument("--overwrite", action="store_true", help="redo (model, set) pairs that already have scores")
    args = p.parse_args(argv)

    manifest = json.loads((Path(args.sets) / "manifest.json").read_text())
    sets = [s for s in manifest["sets"] if args.only is None or s["sweep"] in args.only]
    train_max = manifest["train_max_length"]
    checkpoints = [parse_checkpoint(c) for c in args.checkpoint]
    names = [n for n, _ in checkpoints]
    if len(set(names)) != len(names):
        p.error(f"two checkpoints have the same name {names}; use NAME=PATH")
    for _, path in checkpoints:
        if not path.exists():
            p.error(f"checkpoint not found: {path}")

    device = pick_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, path in checkpoints:
        rows += evaluate_model(name, path, sets, args, device)

    with open(out / "results.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    write_markdown(rows, out / "results.md", train_max)
    print(f"\nwrote {out / 'results.csv'} and {out / 'results.md'}")
    print((out / "results.md").read_text())
    if not args.no_plots:
        plot(rows, out, train_max)


if __name__ == "__main__":
    main()
