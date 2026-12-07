#!/usr/bin/env python3
"""Generate the controlled evaluation sets for the scaling experiments.

    python3 generate_scaling.py --out data_scaling

The regular dev set ties context length and project count together (short
contexts never have many projects, and nothing is longer than 2048 tokens),
so it can't say which of the two makes a model fail. This script writes
small dev-style sets where one factor changes and the other is held fixed:

  length/    project count fixed (default K=8), context length swept
             256 .. 8192 tokens; lengths above 2048 are longer than any
             training example (out of distribution)
  projects/  context length fixed (default L=2048), project count swept 2 .. 64

In the length sweep the facts are drawn as if the context were the shortest
length in the sweep (same update counts, same distractor-update budget, same
needle-position bins), so a longer context only adds filler sentences.

Every set is a folder with dev.jsonl and vocab.txt, in exactly the format of
data/dev.jsonl, so predict.py --data-dir <set> and score.py work unchanged.
manifest.json lists the sets. Generation is deterministic, and examples that
also appear in --exclude-dir (default data/) are rejected.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import OrderedDict
from typing import Dict, List, Optional, Set

from synthdata import wordlists as W
from synthdata.generator import (DEFAULT_SEED, LENGTHS, MAX_ATTEMPTS, TASKS, UPDATE_COUNTS, Rng,
                                 bin_options, build_example, example_key, max_statements,
                                 position_range, update_options, write_jsonl)
from synthdata.tokenizer import build_vocab

TRAIN_MAX_LENGTH = max(LENGTHS)
DEFAULT_LENGTHS = (256, 512, 1024, 2048, 4096, 8192)
DEFAULT_LENGTH_SWEEP_K = 8
DEFAULT_KS = (2, 4, 8, 16, 32, 64)
DEFAULT_PROJECT_SWEEP_L = 2048


def distractor_counts(rng: Rng, budget_length: int, K: int, U: int) -> List[int]:
    """Same rule as synthdata.generator.distractor_update_counts, except that the
    statement budget comes from `budget_length` instead of the real length."""
    budget = max_statements(budget_length) - K - 2 * U
    counts = [U] + [0] * (K - 2)
    for i in range(1, 1 + rng.randint(0, K - 2)):
        u = min(rng.choice(UPDATE_COUNTS), budget)
        if u <= 0:
            break
        counts[i] = u
        budget -= u
    return counts


def sample_fixed_settings(rng: Rng, L: int, K: int, ref_length: int) -> Dict:
    """Settings for one example with context length L and K projects.

    Task, update count, needle bin and distractor updates are drawn as the main
    generator would draw them for a context of `ref_length` tokens (<= L). With
    ref_length == L this is the main design restricted to one (L, K) cell.
    """
    task = rng.choice(TASKS)
    U = rng.choice(update_options(task, ref_length, K))
    # Bins feasible at ref_length are also feasible at any longer L.
    b = rng.choice(bin_options(ref_length, U))
    lo, hi = position_range(L, U, b)
    return {"task": task, "L": L, "K": K, "U": U, "bin": b, "p": rng.uniform(lo, hi),
            "dist_updates": distractor_counts(rng, ref_length, K, U)}


def check_feasible(L: int, K: int, ref_length: int) -> None:
    if ref_length > L:
        raise SystemExit(f"reference length {ref_length} is longer than L={L}")
    if K > len(W.NAMES):
        raise SystemExit(f"K={K} is more than the {len(W.NAMES)} project names")
    for task in TASKS:
        us = update_options(task, ref_length, K)
        if not us or any(not bin_options(ref_length, U) for U in us):
            raise SystemExit(f"K={K} projects don't fit in {ref_length} tokens for the {task} task")


def generate_set(name: str, L: int, K: int, ref_length: int, n: int, seed: int,
                 seen: Set[str]) -> List[Dict]:
    check_feasible(L, K, ref_length)
    rng = Rng(f"{seed}-scaling-{name}")
    records: List[Dict] = []
    while len(records) < n:
        settings = sample_fixed_settings(rng, L, K, ref_length)
        rec: Optional[Dict] = None
        for _ in range(MAX_ATTEMPTS):
            rec = build_example(rng, settings)
            if rec is not None:
                break
        if rec is None:
            raise RuntimeError(f"could not build an example for {name} with settings {settings}")
        key = example_key(rec)
        if key in seen:
            continue
        seen.add(key)
        records.append(OrderedDict([("id", f"dev-{len(records) + 1:06d}")] + list(rec.items())))
    return records


def existing_keys(exclude_dir: Optional[str]) -> Set[str]:
    keys: Set[str] = set()
    if not exclude_dir:
        return keys
    for split in ("train", "dev", "test"):
        path = os.path.join(exclude_dir, f"{split}.jsonl")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                keys.update(example_key(json.loads(line)) for line in f)
    return keys


def plan_sets(args) -> List[Dict]:
    lengths = sorted(args.lengths)
    sets = []
    for L in lengths:
        sets.append({"name": f"length/L{L:05d}_K{args.length_sweep_k:02d}", "sweep": "length",
                     "context_length": L, "num_entities": args.length_sweep_k,
                     "ref_length": lengths[0]})
    for K in sorted(args.ks):
        sets.append({"name": f"projects/L{args.project_sweep_l:05d}_K{K:02d}", "sweep": "projects",
                     "context_length": args.project_sweep_l, "num_entities": K,
                     "ref_length": args.project_sweep_l})
    for s in sets:
        s["in_distribution"] = s["context_length"] <= TRAIN_MAX_LENGTH
    return sets


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data_scaling")
    ap.add_argument("--n", type=int, default=1000, help="examples per set (default 1000)")
    ap.add_argument("--seed", type=int, default=DEFAULT_SEED)
    ap.add_argument("--lengths", type=int, nargs="+", default=list(DEFAULT_LENGTHS),
                    help="context lengths for the length sweep")
    ap.add_argument("--length-sweep-k", type=int, default=DEFAULT_LENGTH_SWEEP_K,
                    help="project count held fixed in the length sweep")
    ap.add_argument("--ks", type=int, nargs="+", default=list(DEFAULT_KS),
                    help="project counts for the project sweep")
    ap.add_argument("--project-sweep-l", type=int, default=DEFAULT_PROJECT_SWEEP_L,
                    help="context length held fixed in the project sweep")
    ap.add_argument("--exclude-dir", default="data",
                    help="reject examples that also appear in this data folder ('' to skip)")
    args = ap.parse_args(argv)

    start = time.time()
    W.check_wordlists()
    sets = plan_sets(args)
    seen = existing_keys(args.exclude_dir)
    vocab = "\n".join(build_vocab()) + "\n"
    for s in sets:
        t = time.time()
        records = generate_set(s["name"], s["context_length"], s["num_entities"], s["ref_length"],
                               args.n, args.seed, seen)
        folder = os.path.join(args.out, s["name"])
        os.makedirs(folder, exist_ok=True)
        write_jsonl(os.path.join(folder, "dev.jsonl"), records)
        with open(os.path.join(folder, "vocab.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write(vocab)
        s["n"] = len(records)
        s["mean_num_facts"] = round(sum(r["num_facts"] for r in records) / len(records), 2)
        tag = "" if s["in_distribution"] else "  (longer than training)"
        print(f"{s['name']:24s} {len(records):5d} examples  mean facts {s['mean_num_facts']:6.2f}  "
              f"{time.time() - t:5.1f}s{tag}")

    manifest = OrderedDict([
        ("seed", args.seed), ("examples_per_set", args.n), ("train_max_length", TRAIN_MAX_LENGTH),
        ("excluded_overlap_with", args.exclude_dir or None), ("sets", sets),
    ])
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"wrote {len(sets)} sets to {args.out}/ in {time.time() - start:.1f}s")


if __name__ == "__main__":
    main()
