"""How hard is each candidate opponent policy to catch?

The current ModeTag opponent ignores the robot (a mode-driven random walk), so even the
chase-last-seen heuristic catches it ~99% of the time. This script plugs a robot-aware
fleeing opponent into ModeTagEnv (only the opponent's move is changed; the hidden mode
process, observation model and reward are untouched) and measures capture rates for a ladder
of robot policies:

    random      lower bound
    chase       chase-last-seen heuristic (the "very simple policy")
    qmdp        QMDP with the *original* (robot-agnostic) model: a model-mismatched planner
    oracle      chases the true opponent cell every step (privileged; upper bound on how
                catchable the opponent is when information is not the bottleneck)

An opponent is flagged "moderate" when the chase heuristic's capture rate is inside a target
band (default 40-75%) AND the oracle catches it clearly more often than chase (so partial
observability, i.e. the part the HMM / belief methods address, actually matters).

    python scripts/opponent_difficulty.py                      # both experiments, 300 eps
    python scripts/opponent_difficulty.py --env A --episodes 500 --no-qmdp
    python scripts/opponent_difficulty.py --band 0.3 0.6 --out results/opponent_difficulty.csv
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tag_env.evaluation import EVAL_SEEDS, Policy, obs_to_index
from tag_env.mode_baselines import ChaseLastSeenPolicy, QMDPPolicy, RandomPolicy, _step_towards
from tag_env.mode_tag import N_MODES, ModeTagEnv, ModeTagState
from tag_env.presets import MODE_PRESETS

STAY = 4


# --------------------------------------------------------------------------- opponents
class Opponent:
    """Distribution over the opponent's 5 moves (0 up, 1 down, 2 left, 3 right, 4 stay)."""
    name = "?"

    def probs(self, env, robot: int, opp: int, mode: int, p_o: float) -> np.ndarray:
        raise NotImplementedError

    def sample(self, env, robot: int, opp: int, mode: int, p_o: float, rng) -> int:
        """Next opponent cell. Default: draw one of the 5 moves from probs()."""
        d = rng.choice(5, p=self.probs(env, robot, opp, mode, p_o))
        return opp if d == STAY else int(env.grid.move[opp, d])

    @staticmethod
    def mode_probs(mode: int, p_o: float) -> np.ndarray:
        """The original ModeTag move: follow the mode w.p. p_o, else uniform over the rest."""
        p = np.full(5, (1.0 - p_o) / 4.0)
        p[mode] = p_o
        return p

    @staticmethod
    def best_moves(env, opp: int, score: np.ndarray) -> np.ndarray:
        """Uniform distribution over the moves whose landing cell maximises ``score``."""
        cells = np.append(env.grid.move[opp], opp)            # landing cell per move
        s = score[cells]
        p = (s >= s.max() - 1e-9).astype(float)
        return p / p.sum()


class ModeWalk(Opponent):
    """Baseline: today's opponent (ignores the robot)."""
    name = "mode"

    def probs(self, env, robot, opp, mode, p_o):
        return self.mode_probs(mode, p_o)


class Flee(Opponent):
    """W.p. ``p`` take the move that maximises distance from the robot, else mode walk."""

    def __init__(self, p: float):
        self.p, self.name = p, f"flee(p={p:g})"

    def probs(self, env, robot, opp, mode, p_o):
        away = self.best_moves(env, opp, env._dist[robot].astype(float))
        return (1 - self.p) * self.mode_probs(mode, p_o) + self.p * away


def default_opponents():
    return [ModeWalk(), Flee(0.3), Flee(0.5), Flee(0.6), Flee(0.7), Flee(0.8), Flee(1.0)]


# --------------------------------------------------------------------------- env
class ReactiveModeTagEnv(ModeTagEnv):
    """ModeTagEnv whose opponent move comes from an ``Opponent``. It reacts to the robot's
    position at time t (moves are simultaneous). Mode switching is unchanged.

    NOTE: the opponent kernel now depends on the robot cell, so the env's exact-model helpers
    (opponent_kernel / belief_update, used by QMDPPolicy and hmm/) describe the *old*
    opponent. That is intended here: qmdp is a model-mismatched baseline."""

    def __init__(self, opponent: Opponent, **kwargs):
        super().__init__(**kwargs)
        self.opponent_policy = opponent

    def transition(self, state, action, t, rng=None):
        rng = self.np_random if rng is None else rng
        robot, opp, mode = state
        robot_next = int(self.grid.move[robot, action])
        p_o, p_m = self._dynamics_params(t)
        opp_next = self.opponent_policy.sample(self, robot, opp, mode, p_o, rng)
        if self.mode_schedule is not None:
            mode_next = int(self.realization["mode"][min(t + 1, self.max_steps)])
        elif rng.random() < p_m:
            mode_next = mode
        else:
            mode_next = int((mode + 1 + rng.integers(3)) % N_MODES)
        return ModeTagState(robot_next, opp_next, mode_next)


# --------------------------------------------------------------------------- robots
class OracleChase(Policy):
    """Always steps towards the true opponent cell (reads privileged env state)."""

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def reset(self, env, obs):
        self.env = env

    def act(self, obs):
        return _step_towards(self.env, self.env.robot, self.env.opponent, self.rng)


class RobustQMDP(QMDPPolicy):
    """QMDP that survives observations its (robot-agnostic) model calls impossible: the
    belief restarts from the observation. (Flee only makes adjacent moves, which the model
    always allows, so this is a safeguard.)"""

    def update(self, action, obs):
        try:
            super().update(action, obs)
        except ValueError:
            robot, opp = divmod(int(obs) if np.ndim(obs) == 0 else obs_to_index(self.env, obs),
                                self.env.n_cells + 1)
            b = self.env.obs_likelihood(robot, opp, self.t + 1).reshape(self.env.n_cells, -1)
            b[robot] = 0.0
            self.b, self.robot = (b / b.sum()).ravel(), robot
            self.t += 1


def run(env, policy, seeds):
    tagged, lengths = [], []
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        policy.reset(env, obs)
        while True:
            a = int(policy.act(obs))
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
            policy.update(a, obs)
        tagged.append(term)
        lengths.append(env.t)
    tagged, lengths = np.array(tagged, float), np.array(lengths, float)
    n = len(tagged)
    return dict(capture=tagged.mean(), capture_se=tagged.std(ddof=1) / np.sqrt(n),
                length=lengths.mean())


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--env", choices=["A", "B", "both"], default="both")
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--band", type=float, nargs=2, default=(0.40, 0.75),
                    metavar=("LO", "HI"), help="target chase capture rate for 'moderate'")
    ap.add_argument("--min-gap", type=float, default=0.10,
                    help="oracle capture must exceed chase by this much for 'moderate'")
    ap.add_argument("--no-qmdp", action="store_true", help="skip the (slower) QMDP baseline")
    ap.add_argument("--out", default=None, help="optional CSV path")
    ap.add_argument("--only", nargs="*", default=None,
                    help="run only opponents whose name starts with one of these, e.g. "
                         "--only flee")
    args = ap.parse_args()

    seeds = EVAL_SEEDS[:args.episodes]
    envs = ["A", "B"] if args.env == "both" else [args.env]
    robots = {"random": lambda: RandomPolicy(0), "chase": lambda: ChaseLastSeenPolicy(0),
              "qmdp": lambda: RobustQMDP(), "oracle": lambda: OracleChase(0)}
    if args.no_qmdp:
        robots.pop("qmdp")
    lo, hi = args.band

    rows = []
    for e in envs:
        cfg = MODE_PRESETS[f"ModeTag-{e}-v0"]
        print(f"\n=== Experiment {e}  ({cfg['observation']} sensor, p_o={cfg['p_o']}, "
              f"p_m={cfg['p_m']}, {len(seeds)} episodes, capture rate ± s.e.) ===")
        head = f"{'opponent':<34}" + "".join(f"{r:>16}" for r in robots) + "  chase len  verdict"
        print(head + "\n" + "-" * len(head))
        opponents = [o for o in default_opponents()
                     if args.only is None or any(o.name.startswith(k) for k in args.only)]
        for opp in opponents:
            env = ReactiveModeTagEnv(opp, **cfg)
            t0, res = time.time(), {}
            for rname, make in robots.items():
                res[rname] = run(env, make(), seeds)
            c, o = res["chase"]["capture"], res["oracle"]["capture"]
            if c > hi:
                verdict = "too easy"
            elif c < lo:
                verdict = "too hard"
            elif o - c < args.min_gap:
                verdict = "in band, but info doesn't matter"
            else:
                verdict = "MODERATE"
            print(f"{opp.name:<34}"
                  + "".join(f"{res[r]['capture']:>10.1%} ±{res[r]['capture_se']*100:>3.0f}"
                            for r in robots)
                  + f"{res['chase']['length']:>11.1f}  {verdict}   ({time.time() - t0:.0f}s)",
                  flush=True)
            row = dict(env=e, opponent=opp.name, verdict=verdict)
            for r in robots:
                row[f"{r}_capture"] = res[r]["capture"]
                row[f"{r}_capture_se"] = res[r]["capture_se"]
                row[f"{r}_length"] = res[r]["length"]
            rows.append(row)

    if args.out:
        with open(args.out, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
