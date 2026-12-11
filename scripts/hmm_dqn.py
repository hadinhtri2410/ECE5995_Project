"""HMM + DQN on ModeTag (docs/HMM_Theory_and_Tag_Game_Implementation.md, Sec. 8-9), swept
over the "Experiment to do" settings. Sparse reward, gamma = 0.95, 100-step episodes.

Settings (``--setting``, see SETTINGS):
  pm{p_m}_po{p_o}           mode opponent, row/column sensor
                            p_m in {0.9, 0.7, 0.5, 0.3} at p_o = 0.8;
                            p_o in {0.9, 0.7, 0.5, 0.3} at p_m = 0.9 (+ 0.6, 0.4 as extras)
  radius_w{w}               p_m = 0.9, p_o = 0.8, radius sensor; eps(t) is a cubic B-spline
                            with 32 control points uniform in [4 - w, 4 + w],
                            w in {0.01, 1, 2, 3, 4} (+ w = 0, a constant radius 4, as extra).
                            The HMM assumes eps ~ U[4 - w, 4 + w]; it never sees eps(t).
  flee0.6_modewalk          opponent flees from the robot w.p. 0.6, else mode walk
  flee0.6_fleeaware         (p_m = 0.9, p_o = 0.8, row/column). HMM: mode-walk model
                            (misspecified) or flee-aware model (learns p_f too).

Two stages, as in the doc:
  fit     Phase 1: random-robot trajectories, Baum-Welch fit of the HMM from a wrong
          initial guess (flee-aware: best of three starts), then frozen.
  train   Phase 2: DQN on u_t = [robot (x, y), 400-value belief]. Every --eval-every steps
          the greedy policy is scored on EVAL_SEEDS[:--curve-episodes]; at the end on
          EVAL_SEEDS[:--eval-episodes].
  rescore     re-evaluate saved models on EVAL_SEEDS[:--eval-episodes] (default 1000).
  summarize   table over settings (mean ± s.d. over training seeds).

    python scripts/hmm_dqn.py fit --setting pm0.9_po0.8
    python scripts/hmm_dqn.py train --setting pm0.9_po0.8 --seed 0
    python scripts/hmm_dqn.py summarize

"# updates to converge" = gradient steps until the evaluation capture rate first reaches
95% of its final value (final = mean of the last two checkpoints).

Training and fitting seeds start at 1,000,000 and never overlap EVAL_SEEDS.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from hmm import TagHMM, collect_trajectories
from tag_env import ModeTagEnv
from tag_env.evaluation import EVAL_SEEDS, Policy, obs_to_index
from tag_env.metrics import TagMetrics, summarize
from tag_env.mode_baselines import RandomPolicy
from tag_env.schedules import BSplineSchedule

OUT = os.path.join(ROOT, "results", "hmm_sweep")
TRAIN_SEED0 = 1_000_000
FIT_SEED0 = 5_000_000
GAMMA = 0.95


# ------------------------------------------------------------------- settings
def _settings():
    s = {}
    for pm in (0.9, 0.7, 0.5, 0.3):
        s[f"pm{pm}_po0.8"] = dict(group="p_m sweep", p_m=pm, p_o=0.8, obs="row_col")
    # team's p_o sweep is 0.3/0.5/0.7/0.9; 0.4 and 0.6 (the slide's values) are kept as extras
    for po in (0.9, 0.7, 0.6, 0.5, 0.4, 0.3):
        s[f"pm0.9_po{po}"] = dict(group="p_o sweep", p_m=0.9, p_o=po, obs="row_col",
                                  extra=po in (0.6, 0.4))
    # team's radius spreads are 0.01/1/2/3/4; a constant radius (w = 0) is kept as an extra
    for w in (0, 0.01, 1, 2, 3, 4):
        s[f"radius_w{w}"] = dict(group="radius", p_m=0.9, p_o=0.8, obs="radius", w=w,
                                 extra=w == 0)
    for model in ("modewalk", "fleeaware"):
        s[f"flee0.6_{model}"] = dict(group="flee", p_m=0.9, p_o=0.8, obs="row_col",
                                     flee=0.6, hmm=model)
    return s


SETTINGS = _settings()


def make_env(spec):
    kw = dict(p_o=spec["p_o"], p_m=spec["p_m"], reward="sparse", gamma=GAMMA, max_steps=100)
    if spec["obs"] == "radius":
        w = spec["w"]
        # w = 0 means a constant radius of 4. The spline with all control points at 4 gives
        # 3.999999999999999 at some t (round-off), which hides opponents at distance 4.
        eps = 4.0 if w == 0 else BSplineSchedule(lb=4 - w, ub=4 + w, N_ctrl_pts=32, length=100)
        kw.update(observation="radius", eps=eps)
    else:
        kw.update(observation="row_col")
    if spec.get("flee"):
        from opponent_difficulty import Flee, ReactiveModeTagEnv
        env = ReactiveModeTagEnv(Flee(spec["flee"]), **kw)
    else:
        env = ModeTagEnv(**kw)
    env.reset(seed=0)
    return env


def hmm_kwargs(spec):
    kw = {}
    if spec["obs"] == "radius":
        kw["radius_range"] = (4 - spec["w"], 4 + spec["w"])
    if spec.get("hmm") == "fleeaware":
        kw["flee"] = True
    return kw


def load_hmm(env, setting):
    path = os.path.join(OUT, f"fit_{setting}.json")
    if not os.path.exists(path):
        sys.exit(f"{path} not found: run `python scripts/hmm_dqn.py fit --setting {setting}`")
    with open(path) as fh:
        fit = json.load(fh)
    return TagHMM(env, fit["p_o"], fit["p_m"], fit.get("p_f", 0.0), **hmm_kwargs(SETTINGS[setting]))


def _em_run(job):
    """One Baum-Welch run from one initial guess (module-level so it can run in a process)."""
    setting, (p_o, p_m, p_f), trajs, iters, tol, verbose = job
    spec = SETTINGS[setting]
    h = TagHMM(make_env(spec), p_o, p_m, p_f, **hmm_kwargs(spec))
    res = h.baum_welch(trajs, iters=iters, tol=tol, verbose=verbose)
    final_ll = sum(h.log_likelihood(tr) for tr in trajs)
    print(f"  init {p_o, p_m, p_f} -> p_o={res.p_o:.4f} p_m={res.p_m:.4f} p_f={res.p_f:.4f}"
          f"  ({res.iterations} iters, logL {final_ll:.1f})", flush=True)
    return dict(init=[p_o, p_m, p_f], p_o=res.p_o, p_m=res.p_m, p_f=res.p_f,
                iterations=res.iterations, log_likelihood=final_ll, curve=res.log_likelihood)


# ------------------------------------------------------------------- Phase 1
def cmd_fit(args):
    spec = SETTINGS[args.setting]
    env = make_env(spec)
    t0 = time.time()
    trajs = collect_trajectories(env, RandomPolicy(0), range(FIT_SEED0, FIT_SEED0 + args.episodes))
    steps = sum(len(t["obs"]) - 1 for t in trajs)
    print(f"[{args.setting}] {len(trajs)} trajectories, {steps} transitions", flush=True)
    flee = spec.get("hmm") == "fleeaware"
    inits = [(0.6, 0.7, 0.3), (0.8, 0.9, 0.1), (0.5, 0.5, 0.6)] if flee else [(0.6, 0.7, 0.0)]
    from concurrent.futures import ProcessPoolExecutor
    jobs = [(args.setting, init, trajs, args.iters, args.tol, args.verbose) for init in inits]
    if len(jobs) > 1:          # independent EM starts run in parallel processes
        with ProcessPoolExecutor(len(jobs)) as ex:
            runs = list(ex.map(_em_run, jobs))
    else:
        runs = [_em_run(jobs[0])]
    best = max(runs, key=lambda r: r["log_likelihood"])
    os.makedirs(OUT, exist_ok=True)
    out = dict(setting=args.setting, spec=spec, p_o=best["p_o"], p_m=best["p_m"], p_f=best["p_f"],
               iterations=best["iterations"], iterations_total=sum(r["iterations"] for r in runs),
               episodes=args.episodes, transitions=int(steps), runs=runs,
               seconds=time.time() - t0)
    with open(os.path.join(OUT, f"fit_{args.setting}.json"), "w") as fh:
        json.dump(out, fh, indent=1)
    print(f"[{args.setting}] fit p_o={best['p_o']:.4f} p_m={best['p_m']:.4f} p_f={best['p_f']:.4f} "
          f"(true p_o={spec['p_o']}, p_m={spec['p_m']}, p_f={spec.get('flee', 0)}) "
          f"{time.time() - t0:.0f}s", flush=True)


# ------------------------------------------------------------------- features
class Featurizer:
    """u_t = [x/(s-1), y/(s-1), b_t (400)], b_t from the frozen HMM's filter."""

    def __init__(self, env, hmm: TagHMM):
        self.env, self.hmm = env, hmm
        self.n1 = env.n_cells + 1
        self.scale = env.size - 1
        self.dim = 2 + hmm.H

    def reset(self, obs):
        robot, opp = divmod(obs_to_index(self.env, obs), self.n1)
        self.t, self.robot = 0, robot
        self.b = self.hmm.initial_belief(robot, opp)
        return self.features()

    def step(self, obs, terminal: bool):
        robot, opp = divmod(obs_to_index(self.env, obs), self.n1)
        self.t += 1
        self.b = self.hmm.update(self.b, robot, opp, self.t, terminal=terminal,
                                 prev_robot=self.robot)
        self.robot = robot
        return self.features()

    def features(self) -> np.ndarray:
        rx, ry = self.env.grid.coords[self.robot]
        return np.concatenate([[rx / self.scale, ry / self.scale], self.b]).astype(np.float32)


# ------------------------------------------------------------------- Phase 2
def make_net(dim, n_actions=4, hidden=256):
    import torch.nn as nn
    return nn.Sequential(nn.Linear(dim, hidden), nn.ReLU(), nn.Linear(hidden, hidden), nn.ReLU(),
                         nn.Linear(hidden, n_actions))


class Replay:
    def __init__(self, cap, dim):
        self.u = np.zeros((cap, dim), np.float32)
        self.u2 = np.zeros((cap, dim), np.float32)
        self.a = np.zeros(cap, np.int64)
        self.r = np.zeros(cap, np.float32)
        self.d = np.zeros(cap, np.float32)
        self.cap, self.i, self.full = cap, 0, False

    def add(self, u, a, r, u2, d):
        self.u[self.i], self.a[self.i], self.r[self.i], self.u2[self.i], self.d[self.i] = u, a, r, u2, d
        self.i = (self.i + 1) % self.cap
        self.full |= self.i == 0

    def __len__(self):
        return self.cap if self.full else self.i

    def sample(self, rng, n):
        j = rng.integers(len(self), size=n)
        return self.u[j], self.a[j], self.r[j], self.u2[j], self.d[j]


class DQNPolicy(Policy):
    """Greedy policy of the Q-network on the HMM belief features."""

    def __init__(self, net, setting, device):
        self.net, self.setting, self.device = net, setting, device
        self.feat = None

    def reset(self, env, obs):
        if self.feat is None or self.feat.env is not env:
            self.feat = Featurizer(env, load_hmm(env, self.setting))
        self.u = self.feat.reset(obs)

    def act(self, obs):
        import torch
        with torch.no_grad():
            q = self.net(torch.as_tensor(self.u, device=self.device)[None])
        return int(q.argmax())

    def update(self, action, obs):
        self.u = self.feat.step(obs, terminal=False)

    def opponent_estimate(self):
        return self.feat.b


def evaluate_policy(policy, spec, seeds):
    """Same protocol as tag_env.evaluation.evaluate, for envs that are not gym-registered."""
    env = TagMetrics(make_env(spec), gamma=GAMMA)
    for seed in seeds:
        obs, _ = env.reset(seed=int(seed))
        policy.reset(env.unwrapped, obs)
        while True:
            env.log_estimate(policy.opponent_estimate())
            a = int(policy.act(obs))
            obs, _, term, trunc, _ = env.step(a)
            if term or trunc:
                break
            policy.update(a, obs)
    return summarize(env.episodes)


def cmd_train(args):
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    spec = SETTINGS[args.setting]
    env = make_env(spec)
    feat = Featurizer(env, load_hmm(env, args.setting))
    q, q_targ = make_net(feat.dim).to(device), make_net(feat.dim).to(device)
    q_targ.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=args.lr)
    buf = Replay(args.buffer, feat.dim)
    tag = f"{args.setting}_s{args.seed}"
    os.makedirs(OUT, exist_ok=True)

    def seed_of(ep):
        return TRAIN_SEED0 + args.seed * 10_000_000 + ep

    curve, episode, updates = [], 0, 0
    obs, _ = env.reset(seed=seed_of(episode))
    u = feat.reset(obs)
    t0 = time.time()
    for step in range(1, args.steps + 1):
        eps = max(args.eps_end, 1.0 - (1.0 - args.eps_end) * step / args.eps_decay)
        if rng.random() < eps:
            a = int(rng.integers(4))
        else:
            with torch.no_grad():
                a = int(q(torch.as_tensor(u, device=device)[None]).argmax())
        obs, r, term, trunc, _ = env.step(a)
        u2 = feat.step(obs, terminal=term)
        buf.add(u, a, r, u2, float(term))        # truncation still bootstraps
        u = u2
        if term or trunc:
            episode += 1
            obs, _ = env.reset(seed=seed_of(episode))
            u = feat.reset(obs)

        if len(buf) >= args.warmup:
            bu, ba, br, bu2, bd = (torch.as_tensor(x, device=device) for x in buf.sample(rng, args.batch))
            with torch.no_grad():
                y = br + GAMMA * (1.0 - bd) * q_targ(bu2).max(1).values      # TD target
            loss = F.mse_loss(q(bu).gather(1, ba[:, None]).squeeze(1), y)    # L_DQN
            opt.zero_grad()
            loss.backward()
            opt.step()
            updates += 1
        if step % args.target_every == 0:
            q_targ.load_state_dict(q.state_dict())
        if step % args.eval_every == 0:
            q.eval()
            s = evaluate_policy(DQNPolicy(q, args.setting, device), spec,
                                EVAL_SEEDS[:args.curve_episodes])
            q.train()
            curve.append(dict(step=step, updates=updates, episodes=episode, capture=s["tagged"],
                              discounted_return=s["discounted_return"], length=s["length"]))
            print(f"[{tag}] step {step:7d} updates {updates:7d} eps {eps:.2f}  eval capture "
                  f"{s['tagged']:6.1%}  disc {s['discounted_return']:7.2f}  len {s['length']:5.1f}  "
                  f"({time.time() - t0:.0f}s)", flush=True)

    torch.save(q.state_dict(), os.path.join(OUT, f"{tag}.pt"))
    q.eval()
    summ = evaluate_policy(DQNPolicy(q, args.setting, device), spec, EVAL_SEEDS[:args.eval_episodes])
    print(f"[{tag}] final: capture {summ['tagged']:.1%}  disc. return "
          f"{summ['discounted_return']:.2f}  length {summ['length']:.1f}", flush=True)
    meta = dict(setting=args.setting, spec=spec, seed=args.seed, steps=args.steps,
                updates=updates, train_seconds=time.time() - t0, curve=curve, args=vars(args))
    with open(os.path.join(OUT, f"{tag}_eval.json"), "w") as fh:
        json.dump(dict(meta=meta, summary=summ), fh, indent=1, default=float)


def cmd_rescore(args):
    """Re-evaluate a saved model on EVAL_SEEDS[:n]; the previous summary is kept under
    summary_<old n>."""
    import torch
    torch.set_num_threads(2)
    tag = f"{args.setting}_s{args.seed}"
    path = os.path.join(OUT, f"{tag}_eval.json")
    with open(path) as fh:
        d = json.load(fh)
    if d["summary"]["episodes"] == args.eval_episodes:
        print(f"[{tag}] already scored on {args.eval_episodes} episodes")
        return
    spec = SETTINGS[args.setting]
    env = make_env(spec)
    net = make_net(2 + env.n_hidden)
    net.load_state_dict(torch.load(os.path.join(OUT, f"{tag}.pt"), map_location="cpu"))
    net.eval()
    summ = evaluate_policy(DQNPolicy(net, args.setting, torch.device("cpu")), spec,
                           EVAL_SEEDS[:args.eval_episodes])
    d[f"summary_{d['summary']['episodes']}"] = d["summary"]
    d["summary"] = summ
    with open(path, "w") as fh:
        json.dump(d, fh, indent=1, default=float)
    print(f"[{tag}] {args.eval_episodes} episodes: capture {summ['tagged']:.1%}  "
          f"return {summ['return']:.2f}  disc. return {summ['discounted_return']:.2f}", flush=True)


# ------------------------------------------------------------------- report
def updates_to_converge(curve, frac=0.95):
    caps = np.array([c["capture"] for c in curve])
    final = caps[-2:].mean()
    hit = np.nonzero(caps >= frac * final)[0]
    return int(curve[hit[0]]["updates"]) if len(hit) else None


def cmd_summarize(args):
    import glob
    rows = []
    for name, spec in SETTINGS.items():
        runs = []
        for p in sorted(glob.glob(os.path.join(OUT, f"{name}_s*_eval.json"))):
            with open(p) as fh:
                runs.append(json.load(fh))
        fit_path = os.path.join(OUT, f"fit_{name}.json")
        fit = json.load(open(fit_path)) if os.path.exists(fit_path) else None
        if not runs:
            continue
        S = lambda k: np.array([r["summary"][k] for r in runs], float)
        upd = [updates_to_converge(r["meta"]["curve"]) for r in runs]
        late = [r["meta"]["curve"][-1]["capture"] - r["meta"]["curve"][-3]["capture"] for r in runs]
        rows.append(dict(setting=name, group=spec["group"], seeds=len(runs),
                         capture=S("tagged").mean(), capture_sd=S("tagged").std(ddof=1) if len(runs) > 1 else 0,
                         ret=S("return").mean(), ret_sd=S("return").std(ddof=1) if len(runs) > 1 else 0,
                         episodes=int(S("episodes").min()), extra=bool(spec.get("extra")),
                         disc=S("discounted_return").mean(),
                         disc_sd=S("discounted_return").std(ddof=1) if len(runs) > 1 else 0,
                         length=S("length").mean(), length_sd=S("length").std(ddof=1) if len(runs) > 1 else 0,
                         est_err=S("estimation_error").mean(), mode_acc=S("mode_accuracy").mean(),
                         updates=float(np.mean([u for u in upd if u is not None])),
                         updates_sd=float(np.std([u for u in upd if u is not None], ddof=1)) if len(upd) > 1 else 0,
                         late_change=float(np.mean(late)),
                         bw_iters=fit["iterations_total"] if fit else None,
                         fit=(fit["p_o"], fit["p_m"], fit["p_f"]) if fit else None))
    with open(os.path.join(OUT, "summary.json"), "w") as fh:
        json.dump(rows, fh, indent=1, default=float)
    print("| Setting | Eval eps | Capture rate | Return (undisc.) | Discounted return | Episode length | "
          "Updates to converge | BW iters | Learned (p_o, p_m, p_f) |\n|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        f = r["fit"]
        name = r["setting"] + (" (extra)" if r["extra"] else "")
        print(f"| {name} | {r['episodes']} | {r['capture']:.1%} ± {r['capture_sd']:.1%} | "
              f"{r['ret']:.1f} ± {r['ret_sd']:.1f} | "
              f"{r['disc']:.2f} ± {r['disc_sd']:.2f} | {r['length']:.1f} ± {r['length_sd']:.1f} | "
              f"{r['updates'] / 1000:.0f}k ± {r['updates_sd'] / 1000:.0f}k | {r['bw_iters']} | "
              f"({f[0]:.3f}, {f[1]:.3f}, {f[2]:.3f}) |")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit", help="Phase 1: Baum-Welch fit")
    f.add_argument("--setting", choices=list(SETTINGS), required=True)
    f.add_argument("--episodes", type=int, default=300)
    f.add_argument("--iters", type=int, default=500)
    f.add_argument("--tol", type=float, default=1e-5, help="stop when no parameter moves more than this")
    f.add_argument("--verbose", action="store_true")
    t = sub.add_parser("train", help="Phase 2: DQN on [robot, belief]")
    t.add_argument("--setting", choices=list(SETTINGS), required=True)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--steps", type=int, default=200_000)
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--batch", type=int, default=128)
    t.add_argument("--buffer", type=int, default=100_000)
    t.add_argument("--warmup", type=int, default=1_000)
    t.add_argument("--target-every", type=int, default=1_000)
    t.add_argument("--eps-decay", type=int, default=100_000)
    t.add_argument("--eps-end", type=float, default=0.05)
    t.add_argument("--eval-every", type=int, default=10_000)
    t.add_argument("--curve-episodes", type=int, default=200)
    t.add_argument("--eval-episodes", type=int, default=1000)
    t.add_argument("--cpu", action="store_true")
    r = sub.add_parser("rescore", help="re-evaluate saved models on more episodes")
    r.add_argument("--setting", choices=list(SETTINGS), required=True)
    r.add_argument("--seed", type=int, required=True)
    r.add_argument("--eval-episodes", type=int, default=1000)
    sub.add_parser("summarize", help="table over settings")
    args = ap.parse_args()
    {"fit": cmd_fit, "train": cmd_train, "rescore": cmd_rescore,
     "summarize": cmd_summarize}[args.cmd](args)


if __name__ == "__main__":
    main()
