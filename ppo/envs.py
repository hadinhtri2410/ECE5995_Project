"""Extra env configs for the PPO experiments, registered on import (not in tag_env/presets.py
yet, so the shared package stays unchanged until the team agrees on them).

ModeTag-Bspline-v0
    Experiment B with the placeholder sine radius replaced by a random smooth curve, drawn
    fresh each episode (tag_env.schedules.BSplineSchedule). Everything else is identical to
    ModeTag-B-v0 (radius visibility, p_o = 0.8, p_m = 0.9, sparse reward).

    Settings: range [1, 5] and mean 3, like the sine; 24 control points, chosen so the radius
    changes as fast as the sine does (mean |change| ~0.16 per step). The spline stays nearer
    the middle than the sine (sd ~0.8 vs 1.4), so it spends less time at radius 1 or 5.
    Because the curve differs every episode, knowing t no longer tells the agent the radius.

ModeTag-Spread-v0
    The team's "varying observation" grid: radius visibility with
    eps(t) = eps_center + eps_spread * S(t), S(t) a random B-spline in [-1, 1] drawn fresh
    each episode. Settings are plain numbers, so they go through --set / env_kwargs:
        gym.make("ModeTag-Spread-v0", eps_spread=2)        # radius 4 +- 2
    eps_spread = 0 is a constant radius of eps_center. ASSUMED to match the teammates' runs
    (S(t) as a B-spline is our reading of their notes; n_ctrl_pts = 24 is our choice): confirm.

ModeTag-Flee-v0
    The team's "flee" setting: experiment A with Tri's robot-aware opponent, which w.p.
    flee_p takes the move that gets it furthest from the robot and otherwise moves like the
    usual mode-driven opponent:  gym.make("ModeTag-Flee-v0", flee_p=0.6).
    The opponent code is NOT copied: Flee and ReactiveModeTagEnv are loaded from Tri's
    scripts/opponent_difficulty.py, so every method uses the one shared copy.

run_tag(env_kwargs) turns non-default env settings into a short run-name part
(p_m=0.3 -> "pm0.3", eps_spread=2 -> "w2"); parse_run_tag inverts it.
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import numpy as np
from gymnasium.envs.registration import register, registry

from tag_env import MODE_PRESETS
from tag_env.mode_tag import ModeTagEnv
from tag_env.schedules import BSplineSchedule, Schedule

BSPLINE_EPS = dict(lb=1.0, ub=5.0, N_ctrl_pts=24, length=100)

EXTRA_PRESETS = {
    "ModeTag-Bspline-v0": {**MODE_PRESETS["ModeTag-B-v0"], "eps": BSplineSchedule(**BSPLINE_EPS)},
}


class SpreadSchedule(Schedule):
    """center + spread * S(t), S(t) a B-spline with control points uniform in [-1, 1]
    (so S(t) stays in [-1, 1]), re-drawn each episode."""

    def __init__(self, center: float = 4.0, spread: float = 1.0, n_ctrl_pts: int = 24,
                 length: int = 100):
        self.center, self.spread = float(center), float(spread)
        self.shape = BSplineSchedule(-1.0, 1.0, n_ctrl_pts, length)

    def sample(self, rng, horizon):
        # draw the shape even when spread = 0, so the env RNG stream (and hence the start
        # state and opponent moves of a seed) is the same for every spread
        s = self.shape.sample(rng, horizon)
        return self.center + self.spread * s


def make_spread_env(eps_spread: float = 1.0, eps_center: float = 4.0, n_ctrl_pts: int = 24,
                    **kwargs) -> ModeTagEnv:
    cfg = {**MODE_PRESETS["ModeTag-B-v0"], **kwargs}
    cfg["eps"] = SpreadSchedule(eps_center, eps_spread, n_ctrl_pts, cfg.get("max_steps", 100))
    return ModeTagEnv(**cfg)


FLEE_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "opponent_difficulty.py"
_flee_module = None


def _load_flee_module():
    """Tri's script as a module (loaded once; its __main__ block doesn't run)."""
    global _flee_module
    if _flee_module is None:
        if not FLEE_SCRIPT.exists():
            raise FileNotFoundError(f"{FLEE_SCRIPT} not found: the flee opponent lives in Tri's "
                                    "script on main (merge main into this branch)")
        spec = importlib.util.spec_from_file_location("opponent_difficulty", FLEE_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _flee_module = mod
    return _flee_module


def make_flee_env(flee_p: float = 0.6, **kwargs) -> ModeTagEnv:
    """Experiment A (row/column visibility, p_o 0.8, p_m 0.9) with Tri's Flee(flee_p)
    opponent; any other ModeTagEnv argument can be overridden."""
    mod = _load_flee_module()
    cfg = {**MODE_PRESETS["ModeTag-A-v0"], **kwargs}
    return mod.ReactiveModeTagEnv(mod.Flee(float(flee_p)), **cfg)


for _id, _kwargs in EXTRA_PRESETS.items():
    if _id not in registry:
        register(id=_id, entry_point="tag_env.mode_tag:ModeTagEnv", kwargs=_kwargs)
if "ModeTag-Spread-v0" not in registry:
    register(id="ModeTag-Spread-v0", entry_point="ppo.envs:make_spread_env")
if "ModeTag-Flee-v0" not in registry:
    register(id="ModeTag-Flee-v0", entry_point="ppo.envs:make_flee_env")


# ------------------------------------------------------------------ run names
TAG_KEYS = {"p_m": "pm", "p_o": "po", "eps_spread": "w", "flee_p": "flee"}


def run_tag(env_kwargs: dict | None) -> str:
    """{'p_m': 0.3, 'p_o': 0.8} -> 'pm0.3_po0.8' (sorted, '' if none). Other keys keep
    their name without underscores, e.g. max_steps=50 -> 'maxsteps50'."""
    parts = []
    for k in sorted(env_kwargs or {}):
        v = env_kwargs[k]
        v = f"{v:g}" if isinstance(v, (int, float)) and not isinstance(v, bool) else str(v)
        parts.append(TAG_KEYS.get(k, k.replace("_", "")) + v)
    return "_".join(parts)


_TAG_PART = re.compile(r"^(?P<key>[a-z]+?)(?P<val>-?\d.*)$")


def parse_run_tag(tag: str) -> dict:
    """Inverse of run_tag for the keys in TAG_KEYS (others are returned under their short
    name). Values come back as floats when they parse."""
    inv = {v: k for k, v in TAG_KEYS.items()}
    out = {}
    for part in filter(None, (tag or "").split("_")):
        m = _TAG_PART.match(part)
        if not m:
            continue
        try:
            val = float(m["val"])
        except ValueError:
            val = m["val"]
        out[inv.get(m["key"], m["key"])] = val
    return out


def env_settings(env_id: str, env_kwargs: dict | None) -> dict:
    """The effective p_m, p_o, observation, eps_spread and flee_p of a run (preset defaults
    overridden by env_kwargs); NaN-free, None where a setting doesn't apply."""
    base = dict(MODE_PRESETS.get(env_id) or EXTRA_PRESETS.get(env_id)
                or MODE_PRESETS["ModeTag-B-v0" if "Spread" in env_id else "ModeTag-A-v0"])
    kw = dict(env_kwargs or {})
    spread = kw.get("eps_spread", 1.0) if env_id == "ModeTag-Spread-v0" else None
    return {"p_m": float(kw.get("p_m", base["p_m"])), "p_o": float(kw.get("p_o", base["p_o"])),
            "observation": kw.get("observation", base.get("observation", "row_col")),
            "eps_spread": spread,
            "flee_p": kw.get("flee_p", 0.6) if env_id == "ModeTag-Flee-v0" else kw.get("flee_p")}
