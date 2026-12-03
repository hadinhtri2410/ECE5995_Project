"""External memory the agent writes to, "memory as an action" (Toro Icarte et al. 2020,
"The act of remembering", the O_k memory; Peshkin, Meuleau & Kaelbling 1999).

The network input is the current observation plus a register of k remembered observations:

    x_t = frame(o_t) ++ slot_1 ... slot_k (newest first) ++ [age_1 ... age_k]   (age optional)

A write at time t shifts frame(o_t) into slot 1 and the oldest slot falls out, like a shift
register. Nothing is written otherwise, so a remembered sighting can stay for the whole
episode. ``age_i`` is the number of turns since the observation in slot i was made, divided
by max_steps (a design choice, cf. the time-since-last-observation input of GRU-D, Che et al.
2018); empty slots are all zeros.

Who decides to write (``write``):
    learned   the agent: its action is (move, write bit), 8 joint actions (O_k)
    auto      hand-coded: write iff the opponent is visible in o_t (ablation)
    always    write every turn: the register is the last k turns, i.e. frame stacking

There is no write cost: overwriting is its own cost, because a write pushes the oldest
memory out. An agent that writes every turn ends up with plain frame stacking.

``rel`` (representation test: "offset", "sign" or "dist"; True means "offset") adds, per
slot, the robot -> remembered opponent features from the robot's *current* cell (what the
chase heuristic walks toward), e.g. [sighting stored, dx, dy]; each frame carries its own
(wrappers.rel_offset).
"""
from __future__ import annotations

import numpy as np

from .wrappers import Featurizer, rel_dim, rel_mode, rel_offset

WRITE_MODES = ("learned", "auto", "always")


class MemoryFeaturizer:
    def __init__(self, env, slots: int, write: str = "learned", age: bool = True,
                 include_time: bool = False, rel=False):
        if slots < 1:
            raise ValueError("memory needs at least one slot")
        if write not in WRITE_MODES:
            raise ValueError(f"write must be one of {WRITE_MODES}")
        self.env = env
        self.base = Featurizer(env, 1, include_time, rel)     # encodes one observation
        self.slots, self.write, self.age, self.rel = slots, write, age, rel_mode(rel)
        self._slot_opp = np.full(slots, -1)                   # remembered opponent cell
        self.hidden_index = 2 * env.n_cells              # the "opponent hidden" bit
        self.max_steps = env.max_steps
        fd = self.base.dim
        self._mem = np.zeros((slots, fd), dtype=np.float32)
        self._ages = np.zeros(slots, dtype=np.float32)
        self._filled = np.zeros(slots, dtype=bool)
        self.cur = None
        self.counts = {"steps": 0, "visible": 0, "write_visible": 0, "write_hidden": 0}

    @property
    def dim(self) -> int:
        return (self.base.dim * (1 + self.slots) + (self.slots if self.age else 0)
                + self.slots * rel_dim(self.rel))

    @property
    def learns_write(self) -> bool:
        return self.write == "learned"

    def _x(self) -> np.ndarray:
        parts = [self.cur, self._mem.ravel()]
        if self.age:
            parts.append(np.where(self._filled, self._ages / self.max_steps, 0.0).astype(np.float32))
        if self.rel:
            parts += [rel_offset(self.env, self.base.robot, int(o), self.rel) for o in self._slot_opp]
        return np.concatenate(parts)

    def reset(self, obs) -> np.ndarray:
        self._mem[:] = 0.0
        self._ages[:] = 0.0
        self._filled[:] = False
        self._slot_opp[:] = -1
        self.cur = self.base.reset(obs)
        return self._x()

    def step(self, obs, write_bit: int = 0) -> np.ndarray:
        """Apply the write decision for the observation acted on (o_t), then move on to
        o_{t+1}. ``write_bit`` is used only when the write is learned."""
        visible = self.cur[self.hidden_index] == 0.0
        if self.write == "learned":
            write = bool(write_bit)
        elif self.write == "auto":
            write = bool(visible)
        else:
            write = True
        c = self.counts
        c["steps"] += 1
        c["visible"] += int(visible)
        c["write_visible" if visible else "write_hidden"] += int(write)
        if write:
            self._mem[1:] = self._mem[:-1].copy()
            self._ages[1:] = self._ages[:-1].copy()
            self._filled[1:] = self._filled[:-1].copy()
            self._slot_opp[1:] = self._slot_opp[:-1].copy()
            self._mem[0], self._ages[0], self._filled[0] = self.cur, 0.0, True
            self._slot_opp[0] = self.base.opp                 # -1 if the opponent was hidden
        self._ages[self._filled] += 1.0
        self.cur = self.base.step(obs)
        return self._x()


def write_rates(counts: dict) -> dict:
    """P(write), P(write | opponent visible), P(write | hidden) from summed counts."""
    s, v = counts["steps"], counts["visible"]
    h = s - v
    w = counts["write_visible"] + counts["write_hidden"]
    nan = float("nan")
    return {"write_rate": w / s if s else nan,
            "write_given_visible": counts["write_visible"] / v if v else nan,
            "write_given_hidden": counts["write_hidden"] / h if h else nan}
