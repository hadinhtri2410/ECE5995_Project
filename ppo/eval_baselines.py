"""Evaluate the reference baselines (random, chase, QMDP) on any env id, including the extra
ones in ppo/envs.py that examples/evaluate.py doesn't know about.

    python -m ppo.eval_baselines --env ModeTag-Bspline-v0 --episodes 500

Writes results/<policy>_<env>.csv (the same naming and columns as the existing baseline
CSVs, so ppo.plot picks them up as reference lines).
"""
from __future__ import annotations

import argparse
import os

from tag_env import EVAL_SEEDS, evaluate
from tag_env import mode_baselines as mode
from tag_env.evaluation import format_summary, save_records

from . import envs  # noqa: F401  (registers the extra env ids)

POLICIES = {
    "random": lambda: mode.RandomPolicy(seed=0),
    "chase": lambda: mode.ChaseLastSeenPolicy(seed=0),
    "qmdp": lambda: mode.QMDPPolicy(replan=False),
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="ModeTag-Bspline-v0")
    p.add_argument("--policies", nargs="+", default=list(POLICIES), choices=list(POLICIES))
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--out-dir", default="results")
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    for name in a.policies:
        records, s = evaluate(POLICIES[name](), a.env, seeds=EVAL_SEEDS[:a.episodes])
        print(format_summary(f"{name} on {a.env}", s), flush=True)
        out = os.path.join(a.out_dir, f"{name}_{a.env}.csv")
        save_records(records, out)
        print("wrote", out)


if __name__ == "__main__":
    main()
