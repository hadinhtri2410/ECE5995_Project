"""PPO with the clipped surrogate objective (Schulman et al. 2017, "Proximal Policy
Optimization Algorithms"), with generalized advantage estimation (Schulman et al. 2016).

The network is feedforward (no recurrence): the policy sees only the current input vector,
which is what makes this the original, memoryless PPO. Any memory comes from the input
features (frame stacking in wrappers.py), never from the network.

Implementation details follow the PPO paper and its reference implementation (OpenAI
baselines ppo2): separate 2 x 64 tanh actor and critic MLPs, orthogonal initialisation,
Adam with a linearly annealed learning rate, per-minibatch advantage normalisation and
global gradient-norm clipping.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical


@dataclass
class PPOConfig:
    total_steps: int = 2_000_000     # environment steps, summed over the parallel envs
    num_envs: int = 8                # N parallel actors
    num_steps: int = 128             # T steps per actor per rollout (batch = N * T)
    lr: float = 2.5e-4
    anneal_lr: bool = True           # linear decay to 0 over training
    gamma: float = 0.95              # matches the env / discounted-return metric
    gae_lambda: float = 0.95
    update_epochs: int = 4           # K epochs over each batch
    num_minibatches: int = 4
    clip_coef: float = 0.2           # epsilon in the clipped objective
    ent_coef: float = 0.01           # c2
    vf_coef: float = 0.5             # c1
    max_grad_norm: float = 0.5
    norm_adv: bool = True
    hidden: int = 64

    @property
    def batch_size(self) -> int:
        return self.num_envs * self.num_steps

    @property
    def minibatch_size(self) -> int:
        return self.batch_size // self.num_minibatches

    @property
    def num_updates(self) -> int:
        return max(1, self.total_steps // self.batch_size)


def layer_init(layer: nn.Linear, std: float = float(np.sqrt(2)), bias: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias)
    return layer


def _mlp(in_dim: int, hidden: int, out_dim: int, out_std: float) -> nn.Sequential:
    return nn.Sequential(
        layer_init(nn.Linear(in_dim, hidden)), nn.Tanh(),
        layer_init(nn.Linear(hidden, hidden)), nn.Tanh(),
        layer_init(nn.Linear(hidden, out_dim), std=out_std),
    )


class ActorCritic(nn.Module):
    """pi(a | x) and V(x) from the same input x, with separate networks."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 64):
        super().__init__()
        self.obs_dim, self.n_actions, self.hidden = obs_dim, n_actions, hidden
        self.actor = _mlp(obs_dim, hidden, n_actions, out_std=0.01)   # near-uniform start
        self.critic = _mlp(obs_dim, hidden, 1, out_std=1.0)

    def value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)

    def dist(self, x: torch.Tensor) -> Categorical:
        return Categorical(logits=self.actor(x))

    def act(self, x: torch.Tensor):
        """Sample actions; returns (action, log_prob, value)."""
        d = self.dist(x)
        a = d.sample()
        return a, d.log_prob(a), self.value(x)


def compute_gae(rewards, values, dones, next_value, gamma: float, lam: float):
    """GAE over a [T, N] rollout.

    ``dones[t]`` is 1 if the episode ended with transition t (terminated or truncated): then
    values[t + 1] belongs to a new episode and is not bootstrapped through. A truncated
    episode's bootstrap gamma * V(final obs) must already be added to ``rewards[t]``.
    Returns (advantages, returns), both [T, N].
    """
    T = rewards.shape[0]
    adv = torch.zeros_like(rewards)
    last = torch.zeros_like(next_value)
    for t in reversed(range(T)):
        v_next = next_value if t == T - 1 else values[t + 1]
        live = 1.0 - dones[t]
        delta = rewards[t] + gamma * v_next * live - values[t]
        last = delta + gamma * lam * live * last
        adv[t] = last
    return adv, adv + values


def ppo_update(model: ActorCritic, optimizer: torch.optim.Optimizer, cfg: PPOConfig,
               obs, actions, logprobs, advantages, returns, values) -> dict:
    """K epochs of minibatch Adam on L = L_clip - c1 L_vf + c2 S (as a loss to minimise).
    All inputs are flat [B, ...] tensors from one rollout. Returns training statistics."""
    B, mb = obs.shape[0], cfg.minibatch_size
    stats = {"policy_loss": [], "value_loss": [], "entropy": [], "approx_kl": [], "clipfrac": []}
    for _ in range(cfg.update_epochs):
        perm = torch.randperm(B)
        for start in range(0, B, mb):
            idx = perm[start:start + mb]
            d = model.dist(obs[idx])
            new_logp = d.log_prob(actions[idx])
            entropy = d.entropy().mean()
            log_ratio = new_logp - logprobs[idx]
            ratio = log_ratio.exp()

            adv = advantages[idx]
            if cfg.norm_adv and adv.numel() > 1:
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)
            pg_loss = torch.max(-adv * ratio,
                                -adv * ratio.clamp(1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)).mean()
            v_loss = 0.5 * (model.value(obs[idx]) - returns[idx]).pow(2).mean()
            loss = pg_loss - cfg.ent_coef * entropy + cfg.vf_coef * v_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            optimizer.step()

            with torch.no_grad():
                stats["policy_loss"].append(pg_loss.item())
                stats["value_loss"].append(v_loss.item())
                stats["entropy"].append(entropy.item())
                stats["approx_kl"].append(((ratio - 1.0) - log_ratio).mean().item())
                stats["clipfrac"].append(((ratio - 1.0).abs() > cfg.clip_coef).float().mean().item())
    out = {k: float(np.mean(v)) for k, v in stats.items()}
    var_y = returns.var().item()
    out["explained_variance"] = (float("nan") if var_y == 0
                                 else 1.0 - (returns - values).var().item() / var_y)
    return out
