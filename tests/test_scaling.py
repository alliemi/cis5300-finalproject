"""Checks for the scaling experiments: generate_scaling.py and run_scaling.py.

The generator tests use only the standard library. The run_scaling test needs
PyTorch and is skipped without it; it scores a tiny untrained model, so it
checks the plumbing (files, scoring, tables), not accuracy.
"""

import contextlib
import csv
import io
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import generate_scaling  # noqa: E402
from synthdata.checks import check_record, load_vocab  # noqa: E402
from synthdata.generator import example_key  # noqa: E402

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

N = 40
LENGTHS = (256, 512, 4096)
KS = (2, 16)
PROJECT_L = 1024


def _records(folder):
    with open(Path(folder) / "dev.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


class TestGenerateScaling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.out = Path(cls.tmp.name) / "scaling"
        argv = ["--out", str(cls.out), "--n", str(N), "--lengths", *map(str, LENGTHS),
                "--ks", *map(str, KS), "--project-sweep-l", str(PROJECT_L), "--exclude-dir", ""]
        with contextlib.redirect_stdout(io.StringIO()):
            generate_scaling.main(argv)
        cls.manifest = json.loads((cls.out / "manifest.json").read_text())

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_manifest_lists_every_set(self):
        sets = self.manifest["sets"]
        self.assertEqual([s["context_length"] for s in sets if s["sweep"] == "length"], list(LENGTHS))
        self.assertEqual([s["num_entities"] for s in sets if s["sweep"] == "projects"], list(KS))
        self.assertEqual([s["in_distribution"] for s in sets if s["sweep"] == "length"], [True, True, False])
        for s in sets:
            self.assertEqual(s["n"], N)
            self.assertTrue((self.out / s["name"] / "vocab.txt").exists())

    def test_records_pass_validation_with_requested_settings(self):
        for s in self.manifest["sets"]:
            folder = self.out / s["name"]
            vocab = load_vocab(str(folder))
            for i, rec in enumerate(_records(folder), start=1):
                self.assertEqual(rec["context_length"], s["context_length"])
                self.assertEqual(rec["num_entities"], s["num_entities"])
                self.assertLessEqual(rec["context_tokens"], rec["context_length"])
                errs = check_record(rec, "dev", i, vocab)
                # The main validator only knows the training lengths (<= 2048).
                errs = [e for e in errs if not e.startswith("context_length")]
                self.assertEqual(errs, [], f"{s['name']} {rec['id']}")

    def test_length_sweep_only_adds_filler(self):
        """Facts are drawn as for the shortest length, so the number of
        statements stays bounded by that length's budget at every length."""
        from synthdata.generator import max_statements
        for s in self.manifest["sets"]:
            if s["sweep"] != "length":
                continue
            for rec in _records(self.out / s["name"]):
                self.assertLessEqual(rec["num_facts"], max_statements(LENGTHS[0]))

    def test_no_duplicates_across_sets(self):
        keys = [example_key(r) for s in self.manifest["sets"] for r in _records(self.out / s["name"])]
        self.assertEqual(len(keys), len(set(keys)))

    def test_deterministic(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "again"
            argv = ["--out", str(out), "--n", "5", "--lengths", "256", "512", "--ks", "2",
                    "--project-sweep-l", "256", "--exclude-dir", ""]
            with contextlib.redirect_stdout(io.StringIO()):
                generate_scaling.main(argv)
                generate_scaling.main(argv + ["--out", str(out) + "2"])
            for name in ("length/L00512_K08", "projects/L00256_K02"):
                self.assertEqual((out / name / "dev.jsonl").read_bytes(),
                                 (Path(str(out) + "2") / name / "dev.jsonl").read_bytes())

    def test_rejects_infeasible_settings(self):
        with self.assertRaises(SystemExit):
            generate_scaling.check_feasible(128, 64, 128)


@unittest.skipUnless(HAVE_TORCH, "PyTorch not installed")
class TestRunScaling(unittest.TestCase):
    def test_scores_every_model_and_set(self):
        import run_scaling
        from models.data import Vocab
        from models.inference import save_checkpoint
        from models.model import LanguageModel, ModelConfig

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            sets = tmp / "sets"
            with contextlib.redirect_stdout(io.StringIO()):
                generate_scaling.main(["--out", str(sets), "--n", "6", "--lengths", "256", "512",
                                       "--ks", "2", "4", "--project-sweep-l", "256", "--exclude-dir", ""])
            vocab = Vocab.load(sets / "length/L00256_K08/vocab.txt")
            ckpts = []
            for att in ("softmax", "linear"):
                torch.manual_seed(0)
                model = LanguageModel(ModelConfig(vocab_size=len(vocab), attention=att,
                                                  d_model=32, n_layers=1, n_heads=2))
                path = tmp / f"{att}-tiny" / "best.pt"
                path.parent.mkdir()
                save_checkpoint(path, model, vocab, step=0)
                ckpts.append(str(path))

            out = tmp / "out"
            argv = ["--sets", str(sets), "--out", str(out), "--device", "cpu", "--no-plots",
                    "--checkpoint", ckpts[0], "--checkpoint", ckpts[1]]
            with contextlib.redirect_stdout(io.StringIO()):
                run_scaling.main(argv)
            with open(out / "results.csv", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2 * 4)
            self.assertEqual({r["model"] for r in rows}, {"softmax-tiny", "linear-tiny"})
            for r in rows:
                self.assertEqual(int(r["n"]), 6)
                rates = sum(float(r[k]) for k in ("accuracy", "stale_rate", "distractor_rate", "other_rate"))
                self.assertAlmostEqual(rates, 1.0, places=3)
                self.assertTrue((out / r["model"] / r["set"] / "pred.jsonl").exists())
            self.assertIn("| 512 |", (out / "results.md").read_text())

            # A rerun reuses the saved scores instead of predicting again.
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                run_scaling.main(argv)
            self.assertEqual(buf.getvalue().count("done earlier"), 8)


if __name__ == "__main__":
    unittest.main()
