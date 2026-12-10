"""Evaluate the reference baselines (random, chase, QMDP) on any env id, including the extra
ones in ppo/envs.py that examples/evaluate.py doesn't know about.

    python -m ppo.eval_baselines --env ModeTag-Bspline-v0 --episodes 500
    python -m ppo.eval_baselines --env ModeTag-A-v0 --set p_m=0.3 --episodes 1000

Writes results/<policy>_<env>[_<settings>].csv, e.g. results/chase_ModeTag-A-v0_pm0.3.csv
(the same naming and columns as the existing baseline CSVs, plus the settings part that
ppo.train uses in run names, so ppo.plot and ppo.table pick them up).
"""
from __future__ import annotations

import argparse
import os

from tag_env import EVAL_SEEDS, evaluate
from tag_env import mode_baselines as mode
from tag_env.evaluation import format_summary, save_records

from .envs import run_tag  # (importing ppo.envs registers the extra env ids)
from .train import parse_set

POLICIES = {
    "random": lambda: mode.RandomPolicy(seed=0),
    "chase": lambda: mode.ChaseLastSeenPolicy(seed=0),
    "qmdp": lambda: mode.QMDPPolicy(replan=False),
}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="ModeTag-Bspline-v0")
    p.add_argument("--policies", nargs="+", default=list(POLICIES), choices=list(POLICIES))
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override an env argument")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--out-dir", default="results")
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)
    kw = parse_set(a.set)
    tag = run_tag(kw)
    for name in a.policies:
        records, s = evaluate(POLICIES[name](), a.env, seeds=EVAL_SEEDS[:a.episodes], env_kwargs=kw)
        print(format_summary(f"{name} on {a.env} {tag}", s), flush=True)
        out = os.path.join(a.out_dir, f"{name}_{a.env}{'_' + tag if tag else ''}.csv")
        save_records(records, out)
        print("wrote", out)


if __name__ == "__main__":
    main()
