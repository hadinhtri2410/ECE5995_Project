"""Benchmark trained PPO checkpoints on the shared evaluation seeds.

    python -m ppo.evaluate_ppo runs/*/model.pt
    python -m ppo.evaluate_ppo runs/ModeTag-A-v0_k1_s0/model.pt --episodes 500 --action both

Each checkpoint is run on the first --episodes of tag_env.EVAL_SEEDS with the env id and
env arguments it was trained with, exactly like examples/evaluate.py runs the baselines.
Writes one per-episode CSV per checkpoint and action mode (same columns as the baseline
CSVs in results/), plus summary.csv aggregated over training seeds:

    results/ppo/<run>_<sample|greedy>.csv
    results/ppo/summary.csv
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
from collections import defaultdict

import numpy as np
import torch

from tag_env import EVAL_SEEDS, evaluate
from tag_env.evaluation import format_summary, save_records

from .memory import write_rates
from .policy import PPOPolicy
from .train import variant_name

SUMMARY_FIELDS = ("env_id", "env_kwargs", "variant", "action", "n_seeds", "episodes",
                  "discounted_return", "discounted_return_sd", "capture_rate", "capture_rate_sd",
                  "length", "capture_time", "visible_fraction",
                  "write_rate", "write_given_visible", "write_given_hidden")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("checkpoints", nargs="+", help="model.pt files (globs allowed)")
    p.add_argument("--episodes", type=int, default=500, help=f"first N of EVAL_SEEDS (max {len(EVAL_SEEDS)})")
    p.add_argument("--action", choices=["sample", "greedy", "both"], default="both")
    p.add_argument("--policy-seed", type=int, default=0, help="RNG seed for sampled actions")
    p.add_argument("--out-dir", default=os.path.join("results", "ppo"))
    a = p.parse_args(argv)
    torch.set_num_threads(1)

    paths = sorted({q for c in a.checkpoints for q in (glob.glob(c) or [c])})
    modes = ["sample", "greedy"] if a.action == "both" else [a.action]
    os.makedirs(a.out_dir, exist_ok=True)
    groups = defaultdict(list)
    for path in paths:
        run = os.path.basename(os.path.dirname(os.path.abspath(path)))
        for mode in modes:
            policy = PPOPolicy.load(path, greedy=(mode == "greedy"), seed=a.policy_seed)
            records, s = evaluate(policy, policy.env_id, seeds=EVAL_SEEDS[:a.episodes],
                                  env_kwargs=policy.env_kwargs)
            counts = policy.write_counts()
            if counts:
                s = {**s, **write_rates(counts)}
            line = format_summary(f"{run} [{mode}]", s)
            if counts:
                line += (f"  P(write|visible) {s['write_given_visible']:.2f}"
                         f"  P(write|hidden) {s['write_given_hidden']:.2f}")
            print(line, flush=True)
            out = os.path.join(a.out_dir, f"{run}_{mode}.csv")
            save_records(records, out)
            key = (policy.env_id, repr(policy.env_kwargs),
                   variant_name(policy.frames, policy.include_time, policy.memory,
                                policy.write, policy.age, policy.rel), mode)
            groups[key].append(s)

    rows = []
    for (env_id, kw, variant, mode), ss in sorted(groups.items()):
        col = lambda k: np.array([s[k] for s in ss], dtype=float)
        sd = lambda k: float(col(k).std(ddof=1)) if len(ss) > 1 else float("nan")
        rows.append({
            "env_id": env_id, "env_kwargs": kw, "variant": variant, "action": mode,
            "n_seeds": len(ss), "episodes": a.episodes,
            "discounted_return": float(col("discounted_return").mean()),
            "discounted_return_sd": sd("discounted_return"),
            "capture_rate": float(col("tagged").mean()), "capture_rate_sd": sd("tagged"),
            "length": float(col("length").mean()),
            "capture_time": float(np.nanmean(col("capture_time"))),
            "visible_fraction": float(col("visible_fraction").mean()),
            **{k: float(np.mean([s.get(k, np.nan) for s in ss]))
               for k in ("write_rate", "write_given_visible", "write_given_hidden")},
        })
    summary_path = os.path.join(a.out_dir, "summary.csv")
    with open(summary_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=SUMMARY_FIELDS)
        w.writeheader()
        w.writerows(rows)

    print(f"\n{'env':19s} {'variant':18s} {'action':7s} {'seeds':>5s}  "
          f"{'disc. return (sd)':>17s}  {'capture (sd)':>15s}  {'length':>6s}  "
          f"{'P(w|vis)':>8s}  {'P(w|hid)':>8s}")
    for r in rows:
        print(f"{r['env_id']:19s} {r['variant']:18s} {r['action']:7s} {r['n_seeds']:5d}  "
              f"{r['discounted_return']:7.2f} ± {r['discounted_return_sd']:<6.2f}  "
              f"{r['capture_rate']:7.1%} ± {r['capture_rate_sd']:<5.1%}  {r['length']:6.1f}  "
              f"{r['write_given_visible']:8.2f}  {r['write_given_hidden']:8.2f}")
    print("wrote", summary_path)


if __name__ == "__main__":
    main()
