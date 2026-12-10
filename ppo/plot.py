"""Learning curves: validation discounted return and capture rate vs. environment steps,
mean ± sd over training seeds, one column per env. Dashed lines are the baselines from
results/<policy>_<env>.csv (evaluated on EVAL_SEEDS, so they are a reference level, not the
same episodes as the validation seeds). Runs with changed env settings are their own column,
named like their run folders (e.g. ModeTag-A-v0_pm0.3), with baselines from
results/<policy>_ModeTag-A-v0_pm0.3.csv (ppo.eval_baselines --set p_m=0.3).

    python -m ppo.plot runs --out results/ppo/learning_curves.png
    python -m ppo.plot runs --envs ModeTag-A-v0_pm0.3 ModeTag-A-v0_pm0.5 --variants k1
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .envs import run_tag  # noqa: E402

BASELINES = {"random": "#9e9e9e", "chase": "#e08214", "qmdp": "#542788"}
METRICS = (("val_discounted_return", "discounted_return", "Discounted return"),
           ("val_capture_rate", "tagged", "Capture rate"))


def load_runs(root: str):
    groups = defaultdict(list)
    for d in sorted(os.listdir(root)):
        cfg_path, prog_path = os.path.join(root, d, "config.json"), os.path.join(root, d, "progress.csv")
        if not (os.path.exists(cfg_path) and os.path.exists(prog_path)):
            continue
        cfg = json.load(open(cfg_path))
        tag = run_tag(cfg.get("env_kwargs"))           # e.g. ModeTag-A-v0_pm0.3
        env_key = cfg["env_id"] + (f"_{tag}" if tag else "")
        rows = [r for r in csv.DictReader(open(prog_path)) if r["val_discounted_return"]]
        if rows:
            groups[(env_key, cfg["variant"])].append(rows)
    return groups


def baseline_level(results_dir: str, policy: str, env_id: str, key: str):
    path = os.path.join(results_dir, f"{policy}_{env_id}.csv")
    if not os.path.exists(path):
        return None
    return float(np.mean([float(r[key]) for r in csv.DictReader(open(path))]))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="?", default="runs")
    p.add_argument("--results", default="results")
    p.add_argument("--out", default=os.path.join("results", "ppo", "learning_curves.png"))
    p.add_argument("--envs", nargs="+", help="only these env ids, with settings if any (ModeTag-A-v0_pm0.3)")
    p.add_argument("--variants", nargs="+", help="only these variants (e.g. k1 k4 m2_auto_age)")
    a = p.parse_args(argv)

    groups = {k: v for k, v in load_runs(a.runs).items()
              if (not a.envs or k[0] in a.envs) and (not a.variants or k[1] in a.variants)}
    if not groups:
        raise SystemExit(f"no matching runs with validation data under {a.runs}")
    envs = sorted({e for e, _ in groups})
    variants = sorted({v for _, v in groups})
    palette = plt.cm.tab10.colors if len(variants) <= 10 else plt.cm.tab20.colors
    colors = {v: palette[i % len(palette)] for i, v in enumerate(variants)}
    fig, axes = plt.subplots(len(METRICS), len(envs), figsize=(5.5 * len(envs), 7),
                             squeeze=False, sharex="col")
    for j, env_id in enumerate(envs):
        for i, (col, base_key, label) in enumerate(METRICS):
            ax = axes[i, j]
            for v in variants:
                runs = groups.get((env_id, v))
                if not runs:
                    continue
                L = min(len(r) for r in runs)
                steps = np.array([float(r["global_step"]) for r in runs[0][:L]])
                Y = np.array([[float(r[col]) for r in run[:L]] for run in runs])
                m = Y.mean(0)
                ax.plot(steps, m, color=colors[v], label=f"PPO {v} (n={len(runs)})")
                if len(runs) > 1:
                    s = Y.std(0, ddof=1)
                    ax.fill_between(steps, m - s, m + s, color=colors[v], alpha=0.2, lw=0)
            for b, c in BASELINES.items():
                lvl = baseline_level(a.results, b, env_id, base_key)
                if lvl is not None:
                    ax.axhline(lvl, color=c, ls="--", lw=1, label=b)
            ax.set_ylabel(label)
            ax.grid(alpha=0.3)
            if i == 0:
                ax.set_title(env_id)
            if i == len(METRICS) - 1:
                ax.set_xlabel("environment steps")
    axes[0, -1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    fig.savefig(a.out, dpi=150)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
