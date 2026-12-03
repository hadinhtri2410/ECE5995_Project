"""Plug a trained PPO network into the shared harness (tag_env.evaluate).

    from ppo.policy import PPOPolicy
    from tag_env import evaluate, EVAL_SEEDS
    policy = PPOPolicy.load("runs/ModeTag-A-v0_k1_s0/model.pt")
    records, summary = evaluate(policy, policy.env_id, EVAL_SEEDS[:500], policy.env_kwargs)

Action selection:
    greedy=False (default)  sample a ~ pi(. | x), with a seeded RNG (reproducible)
    greedy=True             a = argmax pi(. | x)

A memoryless policy in a POMDP can need randomness: a deterministic one can loop forever
once the opponent is out of sight, so the stochastic policy is the main result and greedy
is reported alongside it.

Memory (memory.py): with a learned write the network picks one of 8 joint actions; the
policy keeps the write bit for its own memory and returns only the move (0-3), so
evaluate() and the env never see the memory.
"""
from __future__ import annotations

import numpy as np
import torch

from tag_env.evaluation import Policy

from .agent import ActorCritic
from .wrappers import make_featurizer, rel_mode

N_MOVES = 4


class PPOPolicy(Policy):
    def __init__(self, model: ActorCritic, frames: int = 1, include_time: bool = False,
                 greedy: bool = False, seed: int = 0, env_id: str | None = None,
                 env_kwargs: dict | None = None, memory: int = 0, write: str = "learned",
                 age: bool = False, rel=False):
        self.model = model.eval()
        self.frames, self.include_time = frames, include_time
        self.memory, self.write, self.age, self.rel = memory, write, age, rel_mode(rel)
        self.greedy = greedy
        self.rng = np.random.default_rng(seed)
        self.env_id, self.env_kwargs = env_id, dict(env_kwargs or {})
        self.features = None              # input vector for the latest observation
        self.last_action = None           # latest joint action (move + N_MOVES * write)
        self._feat = None
        self._write_bit = 0

    @classmethod
    def load(cls, path: str, greedy: bool = False, seed: int = 0) -> "PPOPolicy":
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        model = ActorCritic(ckpt["obs_dim"], ckpt["n_actions"], ckpt["hidden"])
        model.load_state_dict(ckpt["model"])
        return cls(model, ckpt["frames"], ckpt["include_time"], greedy=greedy, seed=seed,
                   env_id=ckpt["env_id"], env_kwargs=ckpt["env_kwargs"],
                   memory=ckpt.get("memory", 0), write=ckpt.get("write", "learned"),
                   age=ckpt.get("age", False), rel=ckpt.get("rel", False))

    def reset(self, env, obs) -> None:
        if self._feat is None or self._feat.env is not env:     # reuse: keeps write counts
            self._feat = make_featurizer(env, self.frames, self.include_time, self.memory,
                                         self.write, self.age, self.rel)
            if self._feat.dim != self.model.obs_dim:
                raise ValueError(f"env gives {self._feat.dim} input features, model expects "
                                 f"{self.model.obs_dim}")
        self.features = self._feat.reset(obs)

    def act(self, obs) -> int:
        with torch.no_grad():
            logits = self.model.actor(torch.as_tensor(self.features)).numpy().astype(np.float64)
        if self.greedy:
            a = int(np.argmax(logits))
        else:
            p = np.exp(logits - logits.max())
            a = int(self.rng.choice(len(p), p=p / p.sum()))
        self.last_action = a
        self._write_bit = a // N_MOVES
        return a % N_MOVES

    def update(self, action: int, obs) -> None:
        self.features = self._feat.step(obs, self._write_bit)

    def write_counts(self) -> dict | None:
        return dict(self._feat.counts) if hasattr(self._feat, "counts") else None
