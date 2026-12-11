import json
import os
import random
import sys

import gymnasium as gym
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tag_env
from drqn import Double_DRQN_Impl
from tag_env.evaluation import EVAL_SEEDS
from tag_env.metrics import TagMetrics, summarize
from tag_env.schedules import BSplineSchedule

SEED = 97
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

# eps0=4.0, band in {0.0, 1.0, 2.0, 3.0, 4.0}, n_ctrl=32
p_o = 0.8
p_m = 0.9
eps0 = 4.0
band = 2.0
N_CTRL = 32

eps_sched = BSplineSchedule(
    lb=max(0.0, eps0 - band),
    ub=eps0 + band,
    N_ctrl_pts=N_CTRL,
    length=100,
    degree=3,
)

env_kwargs = {
    "observation": "radius",
    "eps": eps_sched,
    "p_o": p_o,
    "p_m": p_m,
    "reward": "sparse",
    "obs_mode": "vector",
    "obs_include_time": False,
}

device = torch.device("cpu")
env = gym.make("ModeTag-B-v0", **env_kwargs)
obs_dim = env.observation_space.shape[0]
n_actions = env.action_space.n

agent = Double_DRQN_Impl(obs_dim=obs_dim, n_actions=n_actions, hidden_dim=128, gamma=env.unwrapped.gamma, device=device)
agent.update_target_every = 125

total_steps = 1_500_000
train_freq = 16
log_freq = 50_000
eval_every = 25_000
eps_start, eps_end = 1.0, 0.05
eps_decay_steps = int(0.35 * total_steps)

tag = f"eps0{eps0:g}_band{band:g}_N{N_CTRL}"
model_path = f"drqn_exp3_{tag}.pt"
metrics_path = f"drqn_exp3_{tag}_metrics.json"

step = 0
episode = 0
obs, _ = env.reset(seed=SEED)

print(f"Starting Exp 3 ({tag}) training for {total_steps} steps...", flush=True)

while step < total_steps:
    hidden = None
    prev_act = n_actions

    ep_obs = [obs]
    ep_act, ep_rew, ep_done = [], [], []

    while True:
        eps = max(eps_end, eps_start - (eps_start - eps_end) * (step / eps_decay_steps))
        action, hidden = agent.select_action(obs, prev_act, hidden, eps)

        next_obs, reward, terminated, truncated, _ = env.step(action)
        done = bool(terminated or truncated)

        ep_obs.append(next_obs)
        ep_act.append(action)
        ep_rew.append(reward)
        ep_done.append(float(terminated))

        obs = next_obs
        prev_act = action
        step += 1

        if step % log_freq == 0:
            print(f"  [progress] step={step}/{total_steps} | ep={episode} | eps={eps:.3f}", flush=True)

        if step % train_freq == 0:
            agent.train()

        if step % eval_every == 0:
            eval_env = TagMetrics(gym.make("ModeTag-B-v0", **env_kwargs))
            policy = agent.get_policy()
            for s in EVAL_SEEDS[:100]:
                o, _ = eval_env.reset(seed=int(s))
                policy.reset(eval_env.unwrapped, o)
                while True:
                    a = policy.act(o)
                    o, _, term, trunc, _ = eval_env.step(a)
                    if term or trunc:
                        break
                    policy.update(a, o)
            eval_env.close()

            stats = summarize(eval_env.episodes)
            print(
                f"[step {step:>6d} | ep {episode:>4d} | eps {eps:.3f}] "
                f"capture={stats['tagged']:.1%}  "
                f"disc_ret={stats['discounted_return']:.2f}  "
                f"len={stats['length']:.1f}",
                flush=True,
            )

        if done:
            agent.replay.push({
                "obs": np.asarray(ep_obs, dtype=np.float32),
                "act": np.asarray(ep_act, dtype=np.int64),
                "rew": np.asarray(ep_rew, dtype=np.float32),
                "done": np.asarray(ep_done, dtype=np.float32),
            })
            episode += 1
            obs, _ = env.reset()
            break

env.close()
agent.save(model_path)
print(f"DONE -> {model_path}", flush=True)

final_eval_env = TagMetrics(gym.make("ModeTag-B-v0", **env_kwargs))
policy = agent.get_policy()
for s in EVAL_SEEDS[:1000]:
    o, _ = final_eval_env.reset(seed=int(s))
    policy.reset(final_eval_env.unwrapped, o)
    while True:
        a = policy.act(o)
        o, _, term, trunc, _ = final_eval_env.step(a)
        if term or trunc:
            break
        policy.update(a, o)
final_eval_env.close()

final_stats = summarize(final_eval_env.episodes)
results = {
    "seed": SEED,
    "p_o": p_o,
    "p_m": p_m,
    "eps0": eps0,
    "band": band,
    "n_ctrl": N_CTRL,
    "total_steps": step,
    "capture_rate": final_stats["tagged"],
    "mean_return": final_stats["return"],
    "discounted_return": final_stats["discounted_return"],
    "mean_episode_length": final_stats["length"],
}

with open(metrics_path, "w") as fh:
    json.dump(results, fh, indent=2)

print(
    f"FINAL (1000 eps) | "
    f"capture={results['capture_rate']:.1%} | "
    f"mean_ret={results['mean_return']:.2f} | "
    f"disc_ret={results['discounted_return']:.2f} | "
    f"len={results['mean_episode_length']:.1f} ",
    flush=True,
)
print(f"DONE -> {model_path} & {metrics_path}", flush=True)