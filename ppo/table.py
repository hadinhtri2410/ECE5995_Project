"""Results tables from the per-episode CSVs.

    python -m ppo.table                     # every baseline + PPO variant -> results/ppo/all_results.tsv
    python -m ppo.table --format sheet      # the team's grid, laid out like the teammates' sheets
                                            #   -> results/ppo/team/team_<variant>.tsv
    python -m ppo.table --action greedy

Reads results/<policy>_<env>[_<settings>].csv (baselines: ppo.eval_baselines) and
results/ppo/**/<env>[_<settings>]_<variant>_s<seed>_<action>.csv (ppo.evaluate_ppo), where
<settings> is the env-settings part of the run name (pm0.3, w2, ...; ppo.envs.run_tag).
PPO numbers are the mean over training seeds of each seed's mean over episodes; the SDs
are across seeds. Tab-separated, so both paste straight into a spreadsheet.

"all" columns besides the usual metrics:
    Steps opponent hidden   mean turns per episode with the opponent out of view
    Never seen              share of episodes in which the opponent was never visible

"sheet" format: one file per PPO variant, laid out like the teammates' result sheets (method
title row, header, groups Varying pm / Varying po / Varying observation / flee separated by
blank rows, notes), from the runs evaluated into results/ppo/team (env ids ModeTag-A-v0 with
p_m / p_o settings, ModeTag-Spread-v0, ModeTag-Flee-v0). Columns as theirs, plus:
    mean_return             undiscounted, like theirs; mean_discounted_return with gamma
    capture_sd (seeds)      in percentage points
    env_steps_to_converge   PPO's counterpart of their updates_to_converge: environment steps
                            until the validation capture rate first reaches 95% of its final
                            value (runs/<run>/progress.csv; resolution = --val-every updates)
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import re
from collections import defaultdict

import numpy as np

from .envs import env_settings, parse_run_tag, run_tag

EXPERIMENTS = {"ModeTag-A-v0": "A", "ModeTag-Bspline-v0": "B (B-spline)",
               "ModeTag-B-v0": "B (sine, placeholder)", "ModeTag-Spread-v0": "Spread",
               "ModeTag-Flee-v0": "Flee"}
TEAM_ENVS = ("ModeTag-A-v0", "ModeTag-Spread-v0", "ModeTag-Flee-v0")
BASELINES = (("random", "Random", "none", "none"),
             ("chase", "Chase last seen", "(own last-seen rule)", "1 cell"),
             ("qmdp", "QMDP (knows model)", "full model", "belief"))
REL = {"rel": "offset", "sign": "sign", "dist": "distance"}
HEADER = ("Experiment", "Method", "Variant", "Extra input", "Memory", "Seeds",
          "Discounted return", "Return SD (seeds)", "Capture rate", "Episode length",
          "Steps opponent hidden", "Never seen (%)", "Return (undiscounted)", "Capture SD (seeds)")
SHEET_HEADER = ("Exp class", "run", "p_m", "p_o", "observation type", "eps_spread", "flee_p",
                "episodes", "capture_rate_pct", "mean_length", "mean_return",
                "capture_sd (seeds)", "mean_discounted_return", "env_steps_to_converge")
CLASS_ORDER = ("Varying pm", "Varying po", "Varying observation", "flee", "other")
RUN_FILE = re.compile(r"^(?P<env>.+?-v\d+)(?:_(?P<tag>.+?))?_(?P<variant>[km]\d+(?:_[a-z]+)*)"
                      r"_s(?P<seed>\d+)_(?P<action>sample|greedy)\.csv$")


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
    return {"d": col("discounted_return").mean(), "r": col("return").mean(),
            "c": col("tagged").mean(), "L": length.mean(), "h": (length * (1 - vis)).mean(),
            "n": float(np.mean(vis == 0)), "episodes": len(rows)}


def steps_to_converge(progress_path: str, frac: float = 0.95):
    """Environment steps until val capture first reaches frac x its final value."""
    if not os.path.exists(progress_path):
        return None
    rows = [r for r in csv.DictReader(open(progress_path)) if r.get("val_capture_rate")]
    if not rows:
        return None
    cap = np.array([float(r["val_capture_rate"]) for r in rows])
    step = np.array([float(r["global_step"]) for r in rows])
    return float(step[np.argmax(cap >= frac * cap[-1])])


def _mean(per_seed, k):
    return float(np.mean([s[k] for s in per_seed]))


def _sd(per_seed, k, scale=1.0):
    return (f"{scale * np.std([s[k] for s in per_seed], ddof=1):.2f}" if len(per_seed) > 1 else "")


def collect(results: str, action: str, sub: str = "ppo"):
    """{(env, tag, variant): {seed: path}} for PPO under results/<sub>; a re-evaluation
    (later path) wins."""
    runs = defaultdict(dict)
    for path in sorted(glob.glob(os.path.join(results, sub, "**", "*.csv"), recursive=True)):
        m = RUN_FILE.match(os.path.basename(path))
        if m and m["action"] == action:
            runs[(m["env"], m["tag"] or "", m["variant"])][int(m["seed"])] = path
    return runs


def _setting_key(env, tag):
    s = parse_run_tag(tag)
    order = list(EXPERIMENTS).index(env) if env in EXPERIMENTS else len(EXPERIMENTS)
    return (order, env, sorted((k, v if isinstance(v, float) else 0.0) for k, v in s.items()))


def all_table(a, runs):
    lines = ["\t".join(HEADER)]
    settings = sorted({(e, t) for e, t, _ in runs}, key=lambda et: _setting_key(*et))
    for env, tag in settings:
        if a.envs and env not in a.envs:
            continue
        exp = EXPERIMENTS.get(env, env) + (f" [{tag}]" if tag else "")
        for key, method, extra, memory in BASELINES:
            path = os.path.join(a.results, f"{key}_{env}{'_' + tag if tag else ''}.csv")
            if os.path.exists(path):
                s = [episode_stats(path)]
                lines.append("\t".join(_all_row(exp, method, "", extra, memory, s)))
        for v in sorted((v for e, t, v in runs if (e, t) == (env, tag)), key=lambda v: describe(v)[2]):
            extra, memory, _ = describe(v)
            per_seed = [episode_stats(f) for _, f in sorted(runs[(env, tag, v)].items())]
            lines.append("\t".join(_all_row(exp, "PPO", v, extra, memory, per_seed)))
    return lines


def _all_row(exp, method, variant, extra, memory, per_seed):
    m = lambda k: _mean(per_seed, k)
    return (exp, method, variant, extra, memory, str(len(per_seed)), f"{m('d'):.2f}",
            _sd(per_seed, "d"), f"{100 * m('c'):.1f}%", f"{m('L'):.1f}", f"{m('h'):.1f}",
            f"{100 * m('n'):.1f}%", f"{m('r'):.2f}", _sd(per_seed, "c", 100))


def exp_class(env, s):
    if s["flee_p"] is not None or env == "ModeTag-Flee-v0":
        return "flee"
    if env == "ModeTag-Spread-v0":
        return "Varying observation"
    if env == "ModeTag-A-v0" and s["p_o"] == 0.8:
        return "Varying pm"                     # includes the default (p_m 0.9, p_o 0.8)
    if env == "ModeTag-A-v0" and s["p_m"] == 0.9:
        return "Varying po"
    return "other"


TITLES = {"k1": "PPO (original)", "m2_auto_age_sign": "PPO + memory + direction (sign)"}
NOTES = (
    "Each row: mean of 3 training seeds, each evaluated on the same {episodes} episodes "
    "(tag_env.EVAL_SEEDS). Sparse reward, gamma 0.95. mean_return is undiscounted.",
    "PPO: clipped PPO (Schulman et al. 2017), 2M environment steps per seed, same "
    "hyperparameters in every row. {inputs}",
    "env_steps_to_converge = environment steps until the validation capture rate (200 "
    "validation episodes, checked every 10 PPO updates = 10,240 steps) first reaches 95% of its "
    "final value; PPO's counterpart of updates_to_converge, in environment steps. "
    "N/A (did not learn): capture below 10%, so 95% of the final level means nothing.",
    "Varying observation: radius 4 + eps_spread * S(t), S(t) a random B-spline in [-1, 1] "
    "(24 control points) drawn per episode. Flee: Tri's Flee opponent "
    "(scripts/opponent_difficulty.py).",
)
NO_LEARNING_PCT = 10.0     # below this capture rate, "steps to 95% of final" is meaningless
INPUTS = {"k1": "Input: one-hot robot and opponent cells only (no memory).",
          "m2_auto_age_sign": "Input: one-hot cells + 2-slot memory of the last sightings "
                              "(written by a fixed rule) with their age + [seen, sign dx, sign dy] "
                              "to the opponent and to each remembered sighting (hand-designed)."}


def team_rows(a, runs):
    """{variant: [(class, sort key, row cells)]} for the team's grid."""
    out = defaultdict(list)
    for (env, tag, v), seeds in runs.items():
        if env not in TEAM_ENVS:
            continue
        s = env_settings(env, parse_run_tag(tag))
        cls = exp_class(env, s)
        per_seed = [episode_stats(f) for _, f in sorted(seeds.items())]
        conv = [steps_to_converge(os.path.join(a.runs, os.path.basename(f)[:-len(f"_{a.action}.csv")],
                                               "progress.csv")) for _, f in sorted(seeds.items())]
        conv = [c for c in conv if c is not None]
        num = lambda x: "N/A" if x is None else f"{x:g}"
        m = lambda k: _mean(per_seed, k)
        if cls == "Varying observation":
            name, key = f"radius_w{num(s['eps_spread'])}", s["eps_spread"]
        elif cls == "flee":
            name, key = f"flee{num(s['flee_p'])}", s["flee_p"]
        else:
            name, key = f"pm{num(s['p_m'])}_po{num(s['p_o'])}", (s["p_m"] if cls == "Varying pm" else s["p_o"])
        prefix = "ppo" if v == "k1" else f"ppo_{v}"
        out[v].append((cls, key, (
            cls, f"{prefix}_{name}", num(s["p_m"]), num(s["p_o"]), s["observation"],
            num(s["eps_spread"]), num(s["flee_p"]),
            f"{np.mean([p['episodes'] for p in per_seed]):.1f}",
            f"{100 * m('c'):.1f}", f"{m('L'):.1f}", f"{m('r'):.1f}", _sd(per_seed, "c", 100),
            f"{m('d'):.2f}",
            "N/A (did not learn)" if 100 * m("c") < NO_LEARNING_PCT
            else (f"{np.mean(conv):.0f}" if conv else ""))))
    return out


def team_sheet(v, rows):
    """Lines laid out like the teammates' sheets: method title above the metric columns,
    a header row, groups in the team's order with the group name on its first row and a
    blank row between groups, then notes."""
    width = len(SHEET_HEADER)
    title = [""] * width
    title[SHEET_HEADER.index("episodes")] = TITLES.get(v, f"PPO {v}")
    lines = ["\t".join(title), "\t".join(SHEET_HEADER)]
    episodes = "?"
    for cls in CLASS_ORDER:
        group = sorted((r for r in rows if r[0] == cls), key=lambda r: r[1])
        if not group:
            continue
        if len(lines) > 2:
            lines.append("")
        for i, (_, _, cells) in enumerate(group):
            cells = list(cells)
            episodes = cells[SHEET_HEADER.index("episodes")]
            if i:
                cells[0] = ""                   # group name on the first row only
            lines.append("\t".join(cells))
    lines += ["", "Notes"] + [n.format(episodes=episodes.split(".")[0], inputs=INPUTS.get(v, ""))
                              for n in NOTES]
    return lines


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--format", choices=["all", "sheet"], default="all")
    p.add_argument("--results", default="results")
    p.add_argument("--runs", default="runs", help="training runs, for env_steps_to_converge")
    p.add_argument("--envs", nargs="+", default=None,
                   help="only these env ids (format all; default: every env with PPO results)")
    p.add_argument("--action", choices=["sample", "greedy"], default="sample")
    p.add_argument("--ppo-dir", default=None,
                   help="PPO results folder under --results (default: ppo, or ppo/team for sheet)")
    p.add_argument("--out", default=None,
                   help="all: file (default results/ppo/all_results.tsv); sheet: folder for "
                        "team_<variant>.tsv (default results/ppo/team)")
    a = p.parse_args(argv)
    sub = a.ppo_dir or ("ppo" if a.format == "all" else os.path.join("ppo", "team"))
    runs = collect(a.results, a.action, sub)

    if a.format == "all":
        files = {a.out or os.path.join("results", "ppo", "all_results.tsv"): all_table(a, runs)}
    else:
        folder = a.out or os.path.join(a.results, "ppo", "team")
        files = {os.path.join(folder, f"team_{v}.tsv"): team_sheet(v, rows)
                 for v, rows in sorted(team_rows(a, runs).items())}
    for out, lines in files.items():
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(lines) + "\n")
        print("\n".join(lines))
        print("wrote", out, "\n")


if __name__ == "__main__":
    main()
