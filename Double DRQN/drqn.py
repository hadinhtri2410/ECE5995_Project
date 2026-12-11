from __future__ import annotations

import random
from collections import deque
import copy

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from tag_env import Policy

# Recurrent Deep Q-Network (DRQN) implementation
class DRQN(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int = 4, hidden_dim: int = 128):
        super().__init__()
        self.obs_dim = obs_dim
        self.n_actions = n_actions
        self.hidden_dim = hidden_dim

        self.fc_in = nn.Linear(obs_dim + n_actions, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True) # can be changed to LSTM if needed
        self.fc_out = nn.Linear(hidden_dim, n_actions)

    def forward(
        self,
        obs: torch.Tensor,
        prev_act: torch.Tensor,
        hidden: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        act_oh = F.one_hot(prev_act, num_classes=self.n_actions + 1)[..., : self.n_actions].float()
        
        # Concatenate observation and previous action one-hot encoding
        x = torch.cat([obs, act_oh], dim=-1)
        
        # FC -> ReLU -> GRU -> FC
        x = F.relu(self.fc_in(x))
        out, hidden = self.gru(x, hidden)
        q_vals = self.fc_out(out)
        return q_vals, hidden

    def init_hidden(self, batch_size: int = 1, device: torch.device | None = None) -> torch.Tensor:
        return torch.zeros(1, batch_size, self.hidden_dim, device=device)

# Policy wrapper for DRQN
class DRQNPolicy(Policy):
    def __init__(self, model: DRQN, device: torch.device):
        self.model = model.to(device).eval()
        self.device = device
        self.hidden: torch.Tensor | None = None
        self.prev_action: int = model.n_actions

    def reset(self, env, obs) -> None:
        self.hidden = self.model.init_hidden(batch_size=1, device=self.device)
        self.prev_action = self.model.n_actions

    def act(self, obs) -> int:
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).view(1, 1, -1)
            pa_t = torch.tensor([[self.prev_action]], dtype=torch.long, device=self.device)
            q_vals, self.hidden = self.model(obs_t, pa_t, self.hidden)
            return int(q_vals.argmax(dim=-1).item())

    def update(self, action: int, obs) -> None:
        self.prev_action = int(action)

# Replay buffer for storing episodes
class EpisodeReplayBuffer:
    def __init__(self, capacity: int = 5000):
        self.buffer: deque[dict[str, np.ndarray]] = deque(maxlen=capacity)

    def push(self, episode: dict[str, np.ndarray]) -> None:
        self.buffer.append(episode)

    def sample(self, batch_size: int, n_actions: int, device: torch.device):
        batch = random.sample(self.buffer, batch_size)
        max_len = max(len(ep["act"]) for ep in batch)
        obs_dim = batch[0]["obs"].shape[-1]

        full_obs = np.zeros((batch_size, max_len + 1, obs_dim), dtype=np.float32)
        full_prev_act = np.full((batch_size, max_len + 1), n_actions, dtype=np.int64)
        act = np.zeros((batch_size, max_len), dtype=np.int64)
        rew = np.zeros((batch_size, max_len), dtype=np.float32)
        done = np.zeros((batch_size, max_len), dtype=np.float32)
        mask = np.zeros((batch_size, max_len), dtype=np.float32)

        for i, ep in enumerate(batch):
            T = len(ep["act"])
            full_obs[i, : T + 1] = ep["obs"]
            # full_prev_act[i, :T] = ep["prev_act"]
            full_prev_act[i, 1 : T + 1] = ep["act"]
            act[i, :T] = ep["act"]
            rew[i, :T] = ep["rew"]
            done[i, :T] = ep["done"]
            mask[i, :T] = 1.0

        return (
            torch.tensor(full_obs, device=device),
            torch.tensor(full_prev_act, device=device),
            torch.tensor(act, device=device),
            torch.tensor(rew, device=device),
            torch.tensor(done, device=device),
            torch.tensor(mask, device=device),
        )

    def __len__(self) -> int:
        return len(self.buffer)


class Double_DRQN_Impl:
    
    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int = 128, gamma: float = 0.95, device: torch.device = torch.device("cpu")):
        self.device = device
        self.n_actions = n_actions
        self.gamma = gamma
        
        self.batch_size = 32
        self.update_target_every = 125
        self.step_count = 0
    
        self.q_net = DRQN(obs_dim, n_actions, hidden_dim=hidden_dim).to(device)
        self.target_net = DRQN(obs_dim, n_actions, hidden_dim=hidden_dim).to(device)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.optimizer = optim.Adam(self.q_net.parameters(), lr=3e-4)
        
        self.replay = EpisodeReplayBuffer(capacity=5000)
    
    def train(self):
        if len(self.replay) < self.batch_size:
            return
        
        obs, prev_act, act, rew, done, mask = self.replay.sample(self.batch_size, self.n_actions, self.device)
        
        online_q_all, _ = self.q_net(obs, prev_act)
        q_values = online_q_all[:, :-1].gather(-1, act.unsqueeze(-1)).squeeze(-1)
        
        with torch.no_grad():
            best_next_act = online_q_all[:, 1:].argmax(dim=-1, keepdim=True)
            target_q_all, _ = self.target_net(obs, prev_act)
            next_q_values = target_q_all[:, 1:].gather(-1, best_next_act).squeeze(-1)
            target_q_values = rew + self.gamma * (1 - done) * next_q_values
        
        loss = ((q_values - target_q_values) ** 2 * mask).sum() / mask.sum().clamp_min(1.0)
        
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.q_net.parameters(), 10.0)   
        self.optimizer.step()
        
        # Update target network
        self.step_count += 1
        if self.step_count % self.update_target_every == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
    
    def select_action(self, obs, prev_act: int, hidden: torch.Tensor | None,epsilon: float):
        
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).view(1, 1, -1)
        prev_act_t = torch.tensor([[prev_act]], dtype=torch.long, device=self.device)
        with torch.no_grad():
            q_values, next_hidden = self.q_net(obs_t, prev_act_t, hidden)

        if random.random() < epsilon:
            action = random.randint(0, self.n_actions - 1)
        else:
            action = int(q_values.argmax(dim=-1).item())
        return action, next_hidden
    
    def save(self, path: str):
        torch.save(self.q_net.state_dict(), path)
        
    def load(self, path: str):
        self.q_net.load_state_dict(torch.load(path, map_location=self.device))
        self.target_net.load_state_dict(self.q_net.state_dict())
        
    def get_policy(self) -> DRQNPolicy:
        return DRQNPolicy(copy.deepcopy(self.q_net), self.device)
        
        