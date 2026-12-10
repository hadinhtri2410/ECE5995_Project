"""What the PPO network sees, and the batch of environments it trains on.

Features. Each frame is the env's own ``obs_mode="vector"`` encoding, built from the
observation only: one-hot(robot cell, n) ++ one-hot(opponent cell or hidden, n + 1),
optionally ++ t / max_steps. The step counter t is counted by the agent itself, so nothing
privileged is used. With ``frames = k`` the input is the last k frames, oldest first, with
zero frames before the start of the episode. k = 1 is plain memoryless PPO.

``Featurizer`` is the only code that turns observations into network inputs. Training
(``EnvBatch``) and evaluation (``policy.PPOPolicy``) both use it, so the two can't disagree.

Seeds. Training episodes are seeded from a stream starting at
``TRAIN_SEED_BASE + run_seed * TRAIN_SEED_BLOCK`` (>= 1,000,000). Validation during training
uses ``VAL_SEEDS`` (200000-200999). Both are disjoint from ``tag_env.EVAL_SEEDS``
(100000-100999), which are reserved for the final benchmark.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

import tag_env  # noqa: F401  (registers the env ids)
from tag_env import EVAL_SEEDS

from . import envs  # noqa: F401  (registers ModeTag-Bspline-v0)
from tag_env.evaluation import obs_to_index

VAL_SEEDS = tuple(range(200_000, 201_000))
TRAIN_SEED_BASE = 1_000_000
TRAIN_SEED_BLOCK = 10_000_000          # seeds available to one training run

_RESERVED = set(EVAL_SEEDS) | set(VAL_SEEDS)
assert max(_RESERVED) < TRAIN_SEED_BASE


def train_seed_range(run_seed: int) -> range:
    """Episode seeds that training run ``run_seed`` may use (never EVAL/VAL seeds)."""
    if run_seed < 0:
        raise ValueError("run_seed must be >= 0")
    start = TRAIN_SEED_BASE + run_seed * TRAIN_SEED_BLOCK
    return range(start, start + TRAIN_SEED_BLOCK)


# Robot -> opponent features (state-minimisation ladder), zeros when the cell is unknown:
#   offset  [known, dx, dy]               direction and size, scaled to [-1, 1]
#   sign    [known, sign(dx), sign(dy)]   direction only (-1 / 0 / +1)
#   dist    [known, |dx| + |dy|]          size only (Manhattan, scaled to [0, 1])
REL_MODES = ("offset", "sign", "dist")
REL_DIMS = {"": 0, "offset": 3, "sign": 3, "dist": 2}
REL_DIM = REL_DIMS["offset"]


def rel_mode(rel) -> str:
    """Normalise a rel setting: False/None/"" -> "", True -> "offset" (old checkpoints)."""
    if rel is True:
        return "offset"
    if not rel:
        return ""
    if rel not in REL_MODES:
        raise ValueError(f"rel must be one of {REL_MODES}")
    return rel


def rel_dim(rel) -> int:
    return REL_DIMS[rel_mode(rel)]


def frame_dim(n_cells: int, include_time: bool, rel=False) -> int:
    return n_cells + (n_cells + 1) + int(include_time) + rel_dim(rel)


def input_dim(n_cells: int, frames: int, include_time: bool, rel=False) -> int:
    return frames * frame_dim(n_cells, include_time, rel)


def rel_offset(env, robot: int, opp: int, mode="offset") -> np.ndarray:
    """Features of the robot -> opponent vector (see REL_MODES); zeros if the opponent
    cell is unknown (opp < 0 or the hidden marker)."""
    mode = rel_mode(mode)
    if opp < 0 or opp >= env.n_cells:
        return np.zeros(REL_DIMS[mode], dtype=np.float32)
    (rx, ry), (ox, oy) = env.grid.coords[robot], env.grid.coords[opp]
    dx, dy = ox - rx, oy - ry
    s = max(env.size - 1, 1)
    if mode == "offset":
        out = [1.0, dx / s, dy / s]
    elif mode == "sign":
        out = [1.0, np.sign(dx), np.sign(dy)]
    else:
        out = [1.0, (abs(dx) + abs(dy)) / (2 * s)]
    return np.array(out, dtype=np.float32)


class Featurizer:
    """Per-episode observation history -> network input vector.

    ``rel`` ("offset", "sign" or "dist"; True means "offset") appends
    rel_offset(robot, opponent) to each frame: information already in the one-hot cells,
    given relative to the robot (the representation test in the PPO notes)."""

    def __init__(self, env, frames: int = 1, include_time: bool = False, rel=False):
        if frames < 1:
            raise ValueError("frames must be >= 1")
        self.env = env                    # unwrapped env: only n_cells / max_steps are used
        self.n = env.n_cells
        self.frames, self.include_time, self.rel = frames, include_time, rel_mode(rel)
        self.max_steps = env.max_steps
        self._buf = np.zeros((frames, frame_dim(self.n, include_time, rel)), dtype=np.float32)
        self.t = 0
        self.robot = self.opp = None      # cells decoded from the latest observation

    @property
    def dim(self) -> int:
        return self._buf.size

    def _frame(self, obs) -> np.ndarray:
        robot, opp = divmod(obs_to_index(self.env, obs), self.n + 1)
        self.robot, self.opp = robot, (opp if opp < self.n else -1)
        f = np.zeros(self._buf.shape[1], dtype=np.float32)
        f[robot] = 1.0
        f[self.n + opp] = 1.0
        if self.include_time:
            f[2 * self.n + 1] = self.t / self.max_steps
        if self.rel:
            f[-rel_dim(self.rel):] = rel_offset(self.env, robot, self.opp, self.rel)
        return f

    def reset(self, obs) -> np.ndarray:
        self.t = 0
        self._buf[:] = 0.0
        self._buf[-1] = self._frame(obs)
        return self._buf.ravel().copy()

    learns_write = False

    def step(self, obs, write_bit: int = 0) -> np.ndarray:
        """``write_bit`` is accepted for a common interface with MemoryFeaturizer; unused."""
        self.t += 1
        self._buf[:-1] = self._buf[1:]
        self._buf[-1] = self._frame(obs)
        return self._buf.ravel().copy()


def make_featurizer(env, frames: int = 1, include_time: bool = False, memory: int = 0,
                    write: str = "learned", age: bool = False, rel=False):
    """Frame stacking (memory = 0) or a k-slot written memory (memory = k, see memory.py)."""
    if memory:
        if frames != 1:
            raise ValueError("use either frame stacking or memory, not both")
        from .memory import MemoryFeaturizer
        return MemoryFeaturizer(env, memory, write, age, include_time, rel)
    return Featurizer(env, frames, include_time, rel)


class EnvBatch:
    """N copies of an env stepped in lockstep. A finished episode is reset in the same step
    with the next training seed; for a truncated episode the features of its final
    observation are returned so the value can be bootstrapped.

    With a learned memory write, the agent's action a in 0..7 is decoded as
    move = a % 4 (sent to the env) and write = a // 4 (sent to the memory)."""

    def __init__(self, env_id: str, env_kwargs: dict | None, num_envs: int, frames: int,
                 include_time: bool, run_seed: int, memory: int = 0, write: str = "learned",
                 age: bool = False, rel=False):
        self.envs = [gym.make(env_id, **(env_kwargs or {})) for _ in range(num_envs)]
        base = self.envs[0].unwrapped
        self.gamma = base.gamma
        self.feats = [make_featurizer(e.unwrapped, frames, include_time, memory, write, age, rel)
                      for e in self.envs]
        self.dim = self.feats[0].dim
        self.n_moves = int(base.action_space.n)
        self.learns_write = self.feats[0].learns_write
        self.n_actions = self.n_moves * (2 if self.learns_write else 1)
        self._seeds = iter(train_seed_range(run_seed))
        self._ep = [None] * num_envs
        self.seeds_used: list[int] = []

    def _start(self, i: int) -> np.ndarray:
        seed = next(self._seeds)
        assert seed not in _RESERVED
        self.seeds_used.append(seed)
        obs, _ = self.envs[i].reset(seed=seed)
        self._ep[i] = {"seed": seed, "return": 0.0, "discounted_return": 0.0, "length": 0}
        return self.feats[i].reset(obs)

    def reset(self) -> np.ndarray:
        return np.stack([self._start(i) for i in range(len(self.envs))])

    def step(self, actions):
        """Returns (x [N, D], reward [N], terminated [N], truncated [N],
        final_x [N, D] (zeros unless truncated), finished episode records)."""
        N = len(self.envs)
        x = np.empty((N, self.dim), dtype=np.float32)
        final_x = np.zeros((N, self.dim), dtype=np.float32)
        rew = np.empty(N, dtype=np.float32)
        term = np.zeros(N, dtype=bool)
        trunc = np.zeros(N, dtype=bool)
        finished = []
        for i, (env, a) in enumerate(zip(self.envs, actions)):
            move, write_bit = int(a) % self.n_moves, int(a) // self.n_moves
            obs, r, te, tr, info = env.step(move)
            ep = self._ep[i]
            ep["discounted_return"] += self.gamma ** ep["length"] * r
            ep["return"] += r
            ep["length"] += 1
            rew[i], term[i], trunc[i] = r, te, tr
            if te or tr:
                if tr:
                    final_x[i] = self.feats[i].step(obs, write_bit)
                finished.append({**ep, "tagged": int(te)})
                x[i] = self._start(i)
            else:
                x[i] = self.feats[i].step(obs, write_bit)
        return x, rew, term, trunc, final_x, finished

    def pop_write_counts(self) -> dict | None:
        """Summed memory write counts since the last call (None without memory)."""
        if not hasattr(self.feats[0], "counts"):
            return None
        total = {}
        for f in self.feats:
            for k, v in f.counts.items():
                total[k] = total.get(k, 0) + v
                f.counts[k] = 0
        return total

    def close(self):
        for e in self.envs:
            e.close()
