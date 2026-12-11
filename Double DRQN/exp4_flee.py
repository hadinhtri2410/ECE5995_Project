import os
import random
import sys
import numpy as np
import torch
import json

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tag_env.evaluation import EVAL_SEEDS, Policy, obs_to_index
from tag_env.mode_baselines import ChaseLastSeenPolicy, QMDPPolicy, RandomPolicy, _step_towards
from tag_env.mode_tag import N_MODES, ModeTagEnv, ModeTagState
from tag_env.presets import MODE_PRESETS

from drqn import Double_DRQN_Impl
from scripts.opponent_difficulty import Flee, ReactiveModeTagEnv
from tag_env.metrics import TagMetrics, summarize

SEED = 97
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(1)

device = torch.device("cpu")
env = ReactiveModeTagEnv(Flee(0.6), **MODE_PRESETS["ModeTag-A-v0"], obs_mode="vector", obs_include_time=False)
# print("env obs_dim:", env.observation_space.shape[0])
obs_dim = env.observation_space.shape[0]
n_actions = env.action_space.n

agent = Double_DRQN_Impl(obs_dim=obs_dim, n_actions=n_actions, hidden_dim=128, gamma=env.gamma, device=device)
agent.update_target_every = 125

# total_steps = 150_000
# train_freq = 4
# eval_every = 15_000
# eps_start, eps_end, eps_decay_steps = 1.0, 0.05, 75_000

total_steps = 1_500_000
train_freq = 16
log_freq = 50_000
eval_every = 25_000
eps_start, eps_end = 1.0, 0.05
eps_decay_steps = int(0.35 * total_steps)

step = 0
episode = 0
obs, _ = env.reset(seed=SEED)

print(f"Starting training for {total_steps} steps...", flush=True)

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
        ep_done.append(float(terminated))  # bootstrap on timeout (truncated), zero out only on capture

        obs = next_obs
        prev_act = action
        step += 1
        
        if step % log_freq == 0:
            print(f"  [progress] step={step}/{total_steps} | ep={episode} | eps={eps:.3f}", flush=True)

        if step % train_freq == 0:
            agent.train()

        if step % eval_every == 0:
            eval_env = TagMetrics(ReactiveModeTagEnv(Flee(0.6), **MODE_PRESETS["ModeTag-A-v0"], obs_mode="vector", obs_include_time=False))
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
agent.save("drqn_exp4_flee06.pt")
print("DONE -> drqn_exp4_flee06.pt", flush=True)

# Final 1000-episode evaluation (matches train_exp1..3)
final_eval_env = TagMetrics(
    ReactiveModeTagEnv(
        Flee(0.6),
        **MODE_PRESETS["ModeTag-A-v0"],
        obs_mode="vector",
        obs_include_time=False,
    )
)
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
    "total_steps": step,
    "capture_rate": final_stats["tagged"],
    "mean_return": final_stats["return"],
    "discounted_return": final_stats["discounted_return"],
    "mean_episode_length": final_stats["length"],
}

with open("drqn_exp4_flee06_metrics.json", "w") as fh:
    json.dump(results, fh, indent=2)

print(
    f"FINAL (1000 eps) | "
    f"capture={results['capture_rate']:.1%} | "
    f"mean_ret={results['mean_return']:.2f} | "
    f"disc_ret={results['discounted_return']:.2f} | "
    f"len={results['mean_episode_length']:.1f} ",
    flush=True,
)
print("DONE -> drqn_exp4_flee06.pt & drqn_exp4_flee06_metrics.json", flush=True)