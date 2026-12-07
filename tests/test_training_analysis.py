"""Checks for learning curves, efficiency and matched curriculum comparisons."""

import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze_training as analysis


class TrainingAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def make_run(self, name, curriculum=0, accuracies=(0.5, 0.96), legacy=False, **changes):
        path = self.root / name
        path.mkdir()
        args = {"attention": "linear", "seed": 0, "curriculum_steps": curriculum, "mlp_ratio": 4.0,
                "steps": 20, "data_dir": "data", "out": str(path), **changes}
        config = {"args": args, "model": {"d_model": 32, "conv_size": 4, "expand_v": 1}}
        if legacy:
            args["kernel"] = config["model"]["kernel"] = "auto"
        (path / "config.json").write_text(json.dumps(config))
        rows = []
        for step, tokens, rate, acc in zip((10, 20), (1000, 3000), (100, 1000), accuracies):
            rows += [{"type": "train", "step": step, "tokens": tokens, "tok_per_s": rate, "loss": 1 / step},
                     {"type": "eval", "step": step, "all": acc}]
        (path / "metrics.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        return path

    def pairs(self, paths):
        runs = [analysis.load_run(path) for path in paths]
        summaries = {run["name"]: analysis.summarize_run(run, 0.95) for run in runs}
        return analysis.curriculum_comparisons(runs, summaries, 0.95)[0]

    def test_efficiency_uses_token_deltas_and_last_duplicate(self):
        path = self.make_run("duplicates")
        first = json.loads((path / "metrics.jsonl").read_text().splitlines()[0])
        first["tok_per_s"] = 200
        with (path / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(first) + "\n")
        run = analysis.load_run(path)
        row = analysis.summarize_run(run, 0.95)
        self.assertEqual(len(run["train"]), 2)
        self.assertEqual(row["training_seconds"], 7)  # 1000/200 + (3000-1000)/1000
        self.assertEqual(row["tokens_per_second"], 3000 / 7)
        self.assertEqual((row["target_step"], row["target_tokens"]), (20, 3000))
        self.assertEqual(row["timing_source"], "estimated")

    def test_curriculum_matches_legacy_configs_but_rejects_unfair_or_incomplete_pairs(self):
        for attention in ("softmax", "linear", "gated_deltanet", "kda"):
            off = self.make_run("off-" + attention, attention=attention)
            on = self.make_run("on-" + attention, attention=attention, curriculum=12,
                               legacy=True, mlp_ratio=4)
            self.assertEqual(len(self.pairs([off, on])), 1)
        for i, change in enumerate(({"seed": 9}, {"data_dir": "different"}, {"steps": 40})):
            mismatch = self.make_run(f"mismatch{i}", curriculum=12, attention=attention, **change)
            self.assertEqual(self.pairs([off, mismatch]), [])
        rows = (on / "metrics.jsonl").read_text().splitlines()
        (on / "metrics.jsonl").write_text("\n".join(rows[:-1]) + "\n")
        pair = self.pairs([off, on])[0]
        self.assertFalse(pair["complete"])
        self.assertIsNone(pair["accuracy_delta"])

    def test_curriculum_outcomes_and_unreached_targets(self):
        cases = ((0.90, 0.98, "only_curriculum_reaches_target"),
                 (0.98, 0.90, "not_required_at_this_budget"),
                 (0.40, 0.50, "neither_reaches_target"))
        for i, (off_acc, on_acc, status) in enumerate(cases):
            off = self.make_run(f"off{i}", accuracies=(0.1, off_acc))
            on = self.make_run(f"on{i}", curriculum=12, accuracies=(0.1, on_acc))
            self.assertEqual(self.pairs([off, on])[0]["status"], status)
            if status == "neither_reaches_target":
                row = analysis.summarize_run(analysis.load_run(off), 0.95)
                for field in ("target_step", "target_tokens", "target_training_seconds"):
                    self.assertIsNone(row[field])

    def test_outputs_preserve_logs_and_report_missing_control(self):
        path = self.make_run("only-on", curriculum=12)
        before = {p: p.read_bytes() for p in path.iterdir()}
        out = self.root / "analysis"
        with contextlib.redirect_stdout(io.StringIO()):
            report = analysis.main(["--runs-dir", str(self.root), "--out", str(out)])
        self.assertEqual(report["curriculum_assessment"]["status"], "insufficient_evidence")
        self.assertEqual({p: p.read_bytes() for p in path.iterdir()}, before)
        self.assertEqual({p.name for p in out.iterdir()},
                         {"learning_curves.png", "training_efficiency.png", "curriculum_ablation.png",
                          "efficiency.csv", "curriculum_pairs.csv", "report.json"})
        self.assertTrue(all(p.stat().st_size > 0 for p in out.iterdir()))


if __name__ == "__main__":
    unittest.main()
