"""How a trained policy tracks the opponent: roll out saved runs on the evaluation seeds and
measure, per setting, how often the opponent is on an edge cell, how often it stays in view,
where captures come from and how often it comes back into view. Used for the report's
explanation of why the memoryless PPO does best when the opponent is most predictable.

    python -m ppo.analyse_tracking                                  # k1 on the p_m / p_o grid
    python -m ppo.analyse_tracking --variant m2_auto_age_sign --episodes 300 --out results/ppo/tracking.csv

Reads runs/<env>_<tag>_<variant>_s<seed>/model.pt (see ppo.train run names). Actions are
sampled from the policy, as in the main evaluation.
"""
from __future__ import annotations

import argparse
import csv
import os

import gymnasium as gym
import numpy as np

from tag_env import EVAL_SEEDS

from . import envs  # noqa: F401  (registers the extra env ids)
from .policy import PPOPolicy

DEFAULT_TAGS = ("pm0.3", "pm0.5", "pm0.7", "pm0.9", "po0.3", "po0.5", "po0.7", "po0.9")
FIELDS = ("tag", "variant", "seeds", "episodes", "capture_pct", "visible_pct",
          "still_visible_pct", "reacquire_pct", "capture_from_visible_pct", "opponent_on_edge_pct")


def track(policy: PPOPolicy, seeds) -> dict:
    """Step-level counts over the given episode seeds."""
    env = gym.make(policy.env_id, **policy.env_kwargs).unwrapped
    size, n = env.size, env.n_cells
    c = {k: [] for k in ("capture", "visible", "still_visible", "reacquire",
                         "capture_from_visible", "on_edge")}
    for ep_seed in seeds:
        obs, _ = env.reset(seed=int(ep_seed))
        policy.reset(env, obs)
        prev = None
        while True:
            visible = obs % (n + 1) != n            # obs index = robot * (n + 1) + opp_obs
            x, y = env.opponent % size, env.opponent // size
            c["visible"].append(visible)
            c["on_edge"].append(x in (0, size - 1) or y in (0, size - 1))
            if prev is not None:
                c["still_visible" if prev else "reacquire"].append(visible)
            a = policy.act(obs)
            obs, _, term, trunc, _ = env.step(a)
            policy.update(a, obs)
            prev = visible
            if term or trunc:
                c["capture"].append(term)
                if term:
                    c["capture_from_visible"].append(visible)
                break
    return c


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--runs", default="runs")
    p.add_argument("--env", default="ModeTag-A-v0")
    p.add_argument("--tags", nargs="+", default=list(DEFAULT_TAGS),
                   help="run-name setting parts, e.g. pm0.3 po0.9")
    p.add_argument("--variant", default="k1")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--episodes", type=int, default=300, help="evaluation episodes per seed")
    p.add_argument("--out", help="optional CSV path")
    a = p.parse_args(argv)

    rows = []
    for tag in a.tags:
        counts = None
        for s in a.seeds:
            path = os.path.join(a.runs, f"{a.env}_{tag}_{a.variant}_s{s}", "model.pt")
            c = track(PPOPolicy.load(path, seed=s), EVAL_SEEDS[:a.episodes])
            counts = c if counts is None else {k: counts[k] + c[k] for k in counts}
        pct = {k: 100 * float(np.mean(v)) if v else float("nan") for k, v in counts.items()}
        rows.append({"tag": tag, "variant": a.variant, "seeds": len(a.seeds),
                     "episodes": a.episodes, "capture_pct": pct["capture"],
                     "visible_pct": pct["visible"], "still_visible_pct": pct["still_visible"],
                     "reacquire_pct": pct["reacquire"],
                     "capture_from_visible_pct": pct["capture_from_visible"],
                     "opponent_on_edge_pct": pct["on_edge"]})
        r = rows[-1]
        print(f"{tag:8s} capture {r['capture_pct']:5.1f} | on edge {r['opponent_on_edge_pct']:5.1f} | "
              f"still visible {r['still_visible_pct']:5.1f} | captures from visible "
              f"{r['capture_from_visible_pct']:5.1f} | reacquire {r['reacquire_pct']:5.1f}")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS)
            w.writeheader()
            w.writerows({k: (round(v, 2) if isinstance(v, float) else v) for k, v in r.items()}
                        for r in rows)
        print("wrote", a.out)


if __name__ == "__main__":
    main()
