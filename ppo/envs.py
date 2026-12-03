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
"""
from gymnasium.envs.registration import register, registry

from tag_env import MODE_PRESETS
from tag_env.schedules import BSplineSchedule

BSPLINE_EPS = dict(lb=1.0, ub=5.0, N_ctrl_pts=24, length=100)

EXTRA_PRESETS = {
    "ModeTag-Bspline-v0": {**MODE_PRESETS["ModeTag-B-v0"], "eps": BSplineSchedule(**BSPLINE_EPS)},
}

for _id, _kwargs in EXTRA_PRESETS.items():
    if _id not in registry:
        register(id=_id, entry_point="tag_env.mode_tag:ModeTagEnv", kwargs=_kwargs)
