"""One table of every evaluated PPO variant and baseline, from the per-episode CSVs.

    python -m ppo.table                                   # -> results/ppo/all_results.tsv
    python -m ppo.table --envs ModeTag-A-v0 ModeTag-Bspline-v0 --action greedy

Reads results/<policy>_<env>.csv (baselines, ppo.eval_baselines / examples/evaluate.py) and
results/ppo/**/<env>_<variant>_s<seed>_<action>.csv (ppo.evaluate_ppo). PPO numbers are the
mean over training seeds of each seed's mean over episodes; "Return SD" is the sd of the
per-seed means. Tab-separated, so it pastes straight into a spreadsheet.

Columns besides the usual metrics:
    Steps opponent hidden   mean turns per episode with the opponent out of view
    Never seen              share of episodes in which the opponent was never visible
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

EXPERIMENTS = {"ModeTag-A-v0": "A", "ModeTag-Bspline-v0": "B (B-spline)",
               "ModeTag-B-v0": "B (sine, placeholder)"}
BASELINES = (("random", "Random", "none", "none"),
             ("chase", "Chase last seen", "(own last-seen rule)", "1 cell"),
             ("qmdp", "QMDP (knows model)", "full model", "belief"))
REL = {"rel": "offset", "sign": "sign", "dist": "distance"}
HEADER = ("Experiment", "Method", "Variant", "Extra input", "Memory", "Seeds",
          "Discounted return", "Return SD (seeds)", "Capture rate", "Episode length",
          "Steps opponent hidden", "Never seen (%)")
RUN_FILE = re.compile(r"^(?P<env>.+?-v\d+)_(?P<variant>.+)_s(?P<seed>\d+)_(?P<action>sample|greedy)\.csv$")


def describe(variant: str):
    """'m2_auto_age_sign' -> ('sign', '2-slot memory (auto write) + age'), plus a sort key."""
    parts = variant.split("_")
    extra = REL.get(parts[-1], "none")
    if extra != "none":
        parts = parts[:-1]
    time = parts[-1] == "t"
    if time:
        parts = parts[:-1]
    if parts[0].startswith("m"):
        k = int(parts[0][1:])
        memory = f"{k}-slot memory ({parts[1]} write)" + (" + age" if "age" in parts[2:] else "")
        order = (2, k, parts[1], "age" in parts[2:])
    else:
        k = int(parts[0][1:])
        memory = "none" if k == 1 else f"{k} frames stacked"
        order = (1 if k > 1 else 0, k, "", False)
    if time:
        extra = "time step" if extra == "none" else f"{extra} + time step"
    rank = ("none", "time step", "distance", "sign", "offset")
    return extra, memory, (order, rank.index(extra) if extra in rank else 9)


def episode_stats(path: str) -> dict:
    rows = list(csv.DictReader(open(path)))
    col = lambda k: np.array([float(r[k]) for r in rows])
    length, vis = col("length"), col("visible_fraction")
    return {"d": col("discounted_return").mean(), "c": col("tagged").mean(), "L": length.mean(),
            "h": (length * (1 - vis)).mean(), "n": float(np.mean(vis == 0))}


def row(exp, method, variant, extra, memory, per_seed):
    m = lambda k: float(np.mean([s[k] for s in per_seed]))
    sd = (f"{np.std([s['d'] for s in per_seed], ddof=1):.2f}" if len(per_seed) > 1 else "")
    return (exp, method, variant, extra, memory, str(len(per_seed)), f"{m('d'):.2f}", sd,
            f"{100 * m('c'):.1f}%", f"{m('L'):.1f}", f"{m('h'):.1f}", f"{100 * m('n'):.1f}%")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--results", default="results")
    p.add_argument("--envs", nargs="+", default=list(EXPERIMENTS), help="env ids, in table order")
    p.add_argument("--action", choices=["sample", "greedy"], default="sample")
    p.add_argument("--out", default=os.path.join("results", "ppo", "all_results.tsv"))
    a = p.parse_args(argv)

    runs = defaultdict(dict)          # (env, variant) -> {seed: path}; a re-evaluation wins
    for path in sorted(glob.glob(os.path.join(a.results, "ppo", "**", "*.csv"), recursive=True)):
        m = RUN_FILE.match(os.path.basename(path))
        if m and m["action"] == a.action:
            runs[(m["env"], m["variant"])][int(m["seed"])] = path

    lines = ["\t".join(HEADER)]
    for env in a.envs:
        exp = EXPERIMENTS.get(env, env)
        for key, method, extra, memory in BASELINES:
            path = os.path.join(a.results, f"{key}_{env}.csv")
            if os.path.exists(path):
                lines.append("\t".join(row(exp, method, "", extra, memory, [episode_stats(path)])))
        variants = sorted((v for e, v in runs if e == env), key=lambda v: describe(v)[2])
        for v in variants:
            extra, memory, _ = describe(v)
            per_seed = [episode_stats(f) for _, f in sorted(runs[(env, v)].items())]
            lines.append("\t".join(row(exp, "PPO", v, extra, memory, per_seed)))

    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
