"""Train PPO on a tag env.

    python -m ppo.train --env ModeTag-A-v0                     # plain PPO, seed 0
    python -m ppo.train --env ModeTag-B-v0 --frames 4 --seed 1  # 4 stacked frames
    python -m ppo.train --env ModeTag-A-v0 --time               # + t / max_steps feature
    python -m ppo.train --env ModeTag-A-v0 --set p_o=0.6 --total-steps 500000
    python -m ppo.train --env ModeTag-A-v0 --memory 2 --write learned --age   # memory as action
    python -m ppo.train --env ModeTag-A-v0 --memory 2 --write auto --age      # write on sightings
    python -m ppo.train --env ModeTag-A-v0 --rel sign     # + [known, sign dx, sign dy] features
    python -m ppo.train --env ModeTag-Spread-v0 --set eps_spread=2   # radius 4 + 2 S(t)

Writes to runs/<env>[_<settings>]_<variant>_s<seed>/ (or --run-dir), e.g.
runs/ModeTag-A-v0_pm0.3_k1_s0 for --set p_m=0.3:
    config.json     everything needed to reproduce the run
    progress.csv    one row per PPO update (training and validation metrics)
    model.pt        final checkpoint, loadable with ppo.policy.PPOPolicy.load

Validation every --val-every updates runs tag_env.evaluate() on VAL_SEEDS (never the
benchmark EVAL_SEEDS) with the stochastic policy.
"""
from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import time
from dataclasses import asdict, fields

import numpy as np
import torch

from tag_env import evaluate

from .agent import ActorCritic, PPOConfig, compute_gae, ppo_update
from .memory import WRITE_MODES, write_rates
from .policy import PPOPolicy
from .envs import run_tag
from .wrappers import REL_MODES, VAL_SEEDS, EnvBatch, rel_mode

PROGRESS_FIELDS = (
    "update", "global_step", "time_s", "lr",
    "train_episodes", "train_return", "train_discounted_return", "train_capture_rate",
    "train_length", "policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac",
    "explained_variance", "write_rate", "write_given_visible", "write_given_hidden",
    "val_discounted_return", "val_discounted_return_se", "val_capture_rate", "val_length",
)


def variant_name(frames: int, include_time: bool, memory: int = 0, write: str = "learned",
                 age: bool = False, rel=False) -> str:
    """e.g. k1, k4_t, m2_auto_age; + _rel (offset), _sign or _dist with rel features."""
    if memory:
        name = f"m{memory}_{write}" + ("_age" if age else "") + ("_t" if include_time else "")
    else:
        name = f"k{frames}" + ("_t" if include_time else "")
    return name + {"": "", "offset": "_rel", "sign": "_sign", "dist": "_dist"}[rel_mode(rel)]


def run_name(env_id: str, env_kwargs: dict | None, variant: str, seed: int) -> str:
    """runs/ folder name: <env>[_<settings>]_<variant>_s<seed>, e.g.
    ModeTag-A-v0_pm0.3_k1_s0, so runs with different --set values never share a folder."""
    tag = run_tag(env_kwargs)
    return f"{env_id}{'_' + tag if tag else ''}_{variant}_s{seed}"


def train(env_id: str = "ModeTag-A-v0", env_kwargs: dict | None = None, frames: int = 1,
          include_time: bool = False, seed: int = 0, cfg: PPOConfig | None = None,
          run_dir: str | None = None, val_every: int = 50, val_episodes: int = 200,
          verbose: bool = True, memory: int = 0, write: str = "learned",
          age: bool = False, rel=False) -> str:
    """Train one PPO run; returns the checkpoint path."""
    cfg = cfg or PPOConfig()
    rel = rel_mode(rel)
    env_kwargs = dict(env_kwargs or {})
    variant = variant_name(frames, include_time, memory, write, age, rel)
    run_dir = run_dir or os.path.join("runs", run_name(env_id, env_kwargs, variant, seed))
    os.makedirs(run_dir, exist_ok=True)
    meta = {"env_id": env_id, "env_kwargs": env_kwargs, "frames": frames,
            "include_time": include_time, "memory": memory, "write": write, "age": age,
            "rel": rel, "seed": seed, "variant": variant,
            "val_every": val_every, "val_episodes": val_episodes, "config": asdict(cfg)}
    with open(os.path.join(run_dir, "config.json"), "w") as fh:
        json.dump(meta, fh, indent=1)

    torch.manual_seed(seed)
    np.random.seed(seed)
    envs = EnvBatch(env_id, env_kwargs, cfg.num_envs, frames, include_time, run_seed=seed,
                    memory=memory, write=write, age=age, rel=rel)
    n_actions = int(envs.n_actions)     # 4 moves, or 8 (move x write) with a learned write
    model = ActorCritic(envs.dim, n_actions, cfg.hidden)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    T, N, D = cfg.num_steps, cfg.num_envs, envs.dim
    obs_buf = torch.zeros((T, N, D))
    act_buf = torch.zeros((T, N), dtype=torch.long)
    logp_buf = torch.zeros((T, N))
    val_buf = torch.zeros((T, N))
    rew_buf = torch.zeros((T, N))
    done_buf = torch.zeros((T, N))

    def validate():
        policy = PPOPolicy(model, frames, include_time, greedy=False, seed=0,
                           memory=memory, write=write, age=age, rel=rel)
        _, s = evaluate(policy, env_id, seeds=VAL_SEEDS[:val_episodes], env_kwargs=env_kwargs)
        model.eval()
        return {"val_discounted_return": s["discounted_return"],
                "val_discounted_return_se": s["discounted_return_se"],
                "val_capture_rate": s["tagged"], "val_length": s["length"]}

    progress_path = os.path.join(run_dir, "progress.csv")
    fh = open(progress_path, "w", newline="")
    writer = csv.DictWriter(fh, fieldnames=PROGRESS_FIELDS)
    writer.writeheader()

    x = torch.as_tensor(envs.reset())
    global_step, t0 = 0, time.time()
    for update in range(1, cfg.num_updates + 1):
        lr = cfg.lr * (1.0 - (update - 1) / cfg.num_updates) if cfg.anneal_lr else cfg.lr
        for g in opt.param_groups:
            g["lr"] = lr

        finished = []
        for t in range(T):
            with torch.no_grad():
                a, logp, v = model.act(x)
            x_next, r, term, trunc, final_x, eps = envs.step(a.numpy())
            r = torch.as_tensor(r)
            if trunc.any():       # time limit is not part of the task: bootstrap through it
                with torch.no_grad():
                    r[trunc] += cfg.gamma * model.value(torch.as_tensor(final_x[trunc]))
            obs_buf[t], act_buf[t], logp_buf[t], val_buf[t] = x, a, logp, v
            rew_buf[t] = r
            done_buf[t] = torch.as_tensor(term | trunc, dtype=torch.float32)
            x = torch.as_tensor(x_next)
            finished += eps
            global_step += N

        with torch.no_grad():
            next_v = model.value(x)
        adv, ret = compute_gae(rew_buf, val_buf, done_buf, next_v, cfg.gamma, cfg.gae_lambda)
        model.train()
        stats = ppo_update(model, opt, cfg, obs_buf.reshape(-1, D), act_buf.reshape(-1),
                           logp_buf.reshape(-1), adv.reshape(-1), ret.reshape(-1),
                           val_buf.reshape(-1))
        model.eval()

        row = {"update": update, "global_step": global_step,
               "time_s": round(time.time() - t0, 2), "lr": lr, **stats,
               "train_episodes": len(finished)}
        counts = envs.pop_write_counts()
        if counts:
            row.update(write_rates(counts))
        if finished:
            row.update(
                train_return=float(np.mean([e["return"] for e in finished])),
                train_discounted_return=float(np.mean([e["discounted_return"] for e in finished])),
                train_capture_rate=float(np.mean([e["tagged"] for e in finished])),
                train_length=float(np.mean([e["length"] for e in finished])))
        if val_every and (update % val_every == 0 or update == cfg.num_updates or update == 1):
            row.update(validate())
            if verbose:
                mem = (f"  P(write|visible) {row['write_given_visible']:.2f}  "
                       f"P(write|hidden) {row['write_given_hidden']:.2f}") if counts else ""
                print(f"update {update}/{cfg.num_updates}  step {global_step}  "
                      f"{row['time_s']:.0f}s  train disc {row.get('train_discounted_return', float('nan')):.2f}  "
                      f"val disc {row['val_discounted_return']:.2f}  "
                      f"val capture {row['val_capture_rate']:.1%}  entropy {row['entropy']:.3f}{mem}",
                      flush=True)
        writer.writerow(row)
        fh.flush()
    fh.close()
    envs.close()

    ckpt_path = os.path.join(run_dir, "model.pt")
    torch.save({"model": model.state_dict(), "obs_dim": model.obs_dim,
                "n_actions": model.n_actions, "hidden": model.hidden, "frames": frames,
                "include_time": include_time, "memory": memory, "write": write, "age": age,
                "rel": rel, "env_id": env_id, "env_kwargs": env_kwargs,
                "seed": seed, "global_step": global_step}, ckpt_path)
    if verbose:
        print("wrote", ckpt_path)
    return ckpt_path


def parse_set(items) -> dict:
    out = {}
    for item in items or []:
        k, v = item.split("=", 1)
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--env", default="ModeTag-A-v0")
    p.add_argument("--frames", type=int, default=1, help="stacked observations (1 = plain PPO)")
    p.add_argument("--time", action="store_true", help="add t / max_steps to each frame")
    p.add_argument("--memory", type=int, default=0, help="memory slots k (0 = no memory)")
    p.add_argument("--write", choices=WRITE_MODES, default="learned",
                   help="who decides to write to memory")
    p.add_argument("--age", action="store_true", help="add each memory slot's age")
    p.add_argument("--rel", nargs="?", const="offset", default="", choices=REL_MODES,
                   help="add robot -> opponent / memory features: offset [known, dx, dy] "
                        "(bare --rel), sign [known, sign dx, sign dy] or dist [known, |dx|+|dy|]")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override an env argument")
    p.add_argument("--run-dir")
    p.add_argument("--val-every", type=int, default=50, help="updates between validations (0 = off)")
    p.add_argument("--val-episodes", type=int, default=200)
    p.add_argument("--threads", type=int, default=1, help="torch CPU threads")
    for f in fields(PPOConfig):     # --total-steps, --lr, --ent-coef, ...
        flag = "--" + f.name.replace("_", "-")
        if f.type in ("bool", bool):
            p.add_argument(flag, type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
        else:
            p.add_argument(flag, type=type(f.default), default=f.default)
    a = p.parse_args(argv)
    torch.set_num_threads(a.threads)
    cfg = PPOConfig(**{f.name: getattr(a, f.name) for f in fields(PPOConfig)})
    train(a.env, parse_set(a.set), a.frames, a.time, a.seed, cfg, a.run_dir,
          a.val_every, a.val_episodes, memory=a.memory, write=a.write, age=a.age, rel=a.rel)


if __name__ == "__main__":
    main()
