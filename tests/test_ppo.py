"""Tests for the PPO baseline (ppo/). Skipped if torch is not installed."""
import os
import sys

import gymnasium as gym
import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import tag_env  # noqa: E402,F401
from tag_env import EVAL_SEEDS, evaluate  # noqa: E402
from ppo.agent import ActorCritic, PPOConfig, compute_gae  # noqa: E402
from ppo.policy import PPOPolicy  # noqa: E402
from ppo.train import train  # noqa: E402
from ppo.wrappers import VAL_SEEDS, EnvBatch, Featurizer, input_dim, train_seed_range  # noqa: E402

ENV_IDS = list(tag_env.MODE_PRESETS)


@pytest.mark.parametrize("env_id", ENV_IDS)
@pytest.mark.parametrize("include_time", [False, True])
def test_features_match_env_vector_encoding(env_id, include_time):
    """One frame == the env's own obs_mode='vector' encoding, built from the discrete obs."""
    disc = gym.make(env_id)
    vec = gym.make(env_id, obs_mode="vector", obs_include_time=include_time)
    o, _ = disc.reset(seed=7)
    v, _ = vec.reset(seed=7)
    f = Featurizer(disc.unwrapped, frames=1, include_time=include_time)
    np.testing.assert_array_equal(f.reset(o), v)
    rng = np.random.default_rng(0)
    for _ in range(100):
        a = int(rng.integers(4))
        o, _, te, tr, _ = disc.step(a)
        v, *_ = vec.step(a)
        np.testing.assert_array_equal(f.step(o), v)
        if te or tr:
            break


def test_frame_stack_order_and_padding():
    env = gym.make("ModeTag-A-v0")
    o0, _ = env.reset(seed=3)
    one = Featurizer(env.unwrapped, 1)
    k3 = Featurizer(env.unwrapped, 3)
    d = one.dim
    x = k3.reset(o0)
    assert x.shape == (3 * d,) and k3.dim == input_dim(100, 3, False)
    np.testing.assert_array_equal(x[:2 * d], 0.0)               # zeros before the start
    f0 = one.reset(o0)
    np.testing.assert_array_equal(x[2 * d:], f0)
    o1, *_ = env.step(0)
    o2, *_ = env.step(3)
    k3.step(o1)
    x = k3.step(o2)
    np.testing.assert_array_equal(x.reshape(3, d), np.stack([f0, one.step(o1), one.step(o2)]))


@pytest.mark.parametrize("frames,include_time", [(1, False), (4, True)])
def test_training_and_evaluation_features_agree(frames, include_time):
    """The features the network trains on equal those PPOPolicy builds inside evaluate()."""
    batch = EnvBatch("ModeTag-B-v0", None, 1, frames, include_time, run_seed=0)
    x = batch.reset()[0]
    seed = batch.seeds_used[0]
    rng = np.random.default_rng(1)
    actions, train_x = [], [x]
    while True:
        a = int(rng.integers(4))
        actions.append(a)
        x_next, _, te, tr, final_x, _ = batch.step([a])
        if te[0] or tr[0]:
            if tr[0]:
                train_x.append(final_x[0])
            break
        train_x.append(x_next[0])

    model = ActorCritic(batch.dim, 4)
    policy = PPOPolicy(model, frames, include_time)
    env = gym.make("ModeTag-B-v0")
    obs, _ = env.reset(seed=seed)
    policy.reset(env.unwrapped, obs)
    eval_x = [policy.features]
    for a in actions:
        obs, _, te, tr, _ = env.step(a)
        if te and not tr:
            break
        policy.update(a, obs)
        eval_x.append(policy.features)
    assert len(eval_x) == len(train_x)
    for u, v in zip(train_x, eval_x):
        np.testing.assert_array_equal(u, v)


def test_training_seeds_never_hit_eval_or_validation_seeds():
    reserved = set(EVAL_SEEDS) | set(VAL_SEEDS)
    ranges = [train_seed_range(s) for s in range(50)]
    for r in ranges:
        assert r.start > max(reserved)
    for r1, r2 in zip(ranges, ranges[1:]):
        assert r1.stop <= r2.start                                # runs don't share seeds
    batch = EnvBatch("ModeTag-A-v0", None, 4, 1, False, run_seed=2)
    batch.reset()
    for _ in range(300):
        batch.step(np.zeros(4, dtype=int))
    assert batch.seeds_used and not set(batch.seeds_used) & reserved
    assert all(s in train_seed_range(2) for s in batch.seeds_used)
    with pytest.raises(ValueError):
        train_seed_range(-1)


def test_gae_matches_discounted_returns():
    gamma, T = 0.9, 5
    r = torch.tensor([[1.0], [0.0], [2.0], [0.0], [1.0]])
    v = torch.zeros(T, 1)
    dones = torch.tensor([[0.0], [0.0], [1.0], [0.0], [0.0]])     # episode ends after t = 2
    next_v = torch.tensor([3.0])
    adv, ret = compute_gae(r, v, dones, next_v, gamma, lam=1.0)
    expect = [1 + gamma ** 2 * 2, gamma * 2, 2, gamma * 1 + gamma ** 2 * 3, 1 + gamma * 3]
    np.testing.assert_allclose(ret[:, 0].numpy(), expect, rtol=1e-6)
    np.testing.assert_allclose(adv.numpy(), ret.numpy())


def test_train_checkpoint_and_evaluate(tmp_path):
    cfg = PPOConfig(total_steps=256, num_envs=2, num_steps=64, num_minibatches=2)
    path = train("ModeTag-A-v0", frames=2, include_time=True, seed=0, cfg=cfg,
                 run_dir=str(tmp_path / "run"), val_every=1, val_episodes=2, verbose=False)
    assert os.path.exists(path)
    rows = open(tmp_path / "run" / "progress.csv").read().splitlines()
    assert len(rows) == 1 + cfg.num_updates
    for greedy in (False, True):
        policy = PPOPolicy.load(path, greedy=greedy)
        records, summary = evaluate(policy, policy.env_id, seeds=EVAL_SEEDS[:3],
                                    env_kwargs=policy.env_kwargs)
        assert summary["episodes"] == 3 and all(1 <= r["length"] <= 100 for r in records)


def test_bspline_env_radius_is_random_per_episode_and_bounded():
    env = gym.make("ModeTag-Bspline-v0").unwrapped
    curves = []
    for seed in (EVAL_SEEDS[0], EVAL_SEEDS[1], EVAL_SEEDS[0]):
        env.reset(seed=int(seed))
        curves.append(env.realization["eps"].copy())
    for c in curves:
        assert c.shape == (101,) and c.min() >= 1.0 and c.max() <= 5.0
    np.testing.assert_array_equal(curves[0], curves[2])            # a seed fixes the curve
    assert np.abs(curves[0] - curves[1]).max() > 0.5                # episodes differ
    assert env.observation == "radius" and env.reward_type == "sparse"
    p_o, p_m = env._dynamics_params(0)
    assert (p_o, p_m) == (0.8, 0.9)                                 # same opponent as B


def _frame(env, obs):
    return Featurizer(env, 1).reset(obs)


def test_memory_register_shifts_on_write_and_ages():
    from ppo.memory import MemoryFeaturizer
    env = gym.make("ModeTag-A-v0")
    base = env.unwrapped
    obs = [env.reset(seed=11)[0]]
    for a in (0, 3, 3, 1):
        obs.append(env.step(a)[0])
    f = [_frame(base, o) for o in obs]
    d = f[0].size
    m = MemoryFeaturizer(base, slots=2, write="learned", age=True)
    assert m.dim == 3 * d + 2
    x = m.reset(obs[0])
    np.testing.assert_array_equal(x[d:], 0.0)                      # empty memory
    x = m.step(obs[1], write_bit=1)                                 # remember o_0
    np.testing.assert_array_equal(x[:d], f[1])
    np.testing.assert_array_equal(x[d:2 * d], f[0])
    np.testing.assert_allclose(x[3 * d:], [1 / 100, 0.0], rtol=1e-6)
    x = m.step(obs[2], write_bit=0)                                 # keep memory
    np.testing.assert_array_equal(x[d:2 * d], f[0])
    np.testing.assert_allclose(x[3 * d:], [2 / 100, 0.0], rtol=1e-6)
    x = m.step(obs[3], write_bit=1)                                 # remember o_2, shift
    np.testing.assert_array_equal(x[d:2 * d], f[2])
    np.testing.assert_array_equal(x[2 * d:3 * d], f[0])
    np.testing.assert_allclose(x[3 * d:], [1 / 100, 3 / 100], rtol=1e-6)
    x = m.step(obs[4], write_bit=1)                                 # o_0 falls out
    np.testing.assert_array_equal(x[d:2 * d], f[3])
    np.testing.assert_array_equal(x[2 * d:3 * d], f[2])


def test_memory_always_is_frame_stacking_and_auto_writes_only_sightings():
    from ppo.memory import MemoryFeaturizer
    env = gym.make("ModeTag-B-v0")
    base = env.unwrapped
    o, _ = env.reset(seed=5)
    always = MemoryFeaturizer(base, 3, "always", age=False)
    stack = Featurizer(base, 4)
    auto = MemoryFeaturizer(base, 2, "auto", age=False)
    always.reset(o), stack.reset(o), auto.reset(o)
    d = _frame(base, o).size
    rng = np.random.default_rng(0)
    visible_seen = []
    for _ in range(60):
        prev_visible = _frame(base, o)[2 * base.n_cells] == 0
        o, _, te, tr, _ = env.step(int(rng.integers(4)))
        if te or tr:
            break
        xa, xs, xu = always.step(o), stack.step(o), auto.step(o)
        # always: current + last 3 (newest first) == stack of 4 (oldest first), reordered
        np.testing.assert_array_equal(xa.reshape(4, d), xs.reshape(4, d)[::-1])
        visible_seen.append(prev_visible)
    c = auto.counts
    assert c["write_hidden"] == 0 and c["write_visible"] == sum(visible_seen) == c["visible"]


@pytest.mark.parametrize("write", ["learned", "auto"])
def test_memory_training_and_evaluation_agree(write):
    """Joint actions chosen by PPOPolicy, replayed through EnvBatch, give identical inputs."""
    batch = EnvBatch("ModeTag-Bspline-v0", None, 1, 1, False, run_seed=3, memory=2,
                     write=write, age=True)
    assert batch.n_actions == (8 if write == "learned" else 4)
    x0 = batch.reset()[0]
    seed = batch.seeds_used[0]
    torch.manual_seed(0)
    policy = PPOPolicy(ActorCritic(batch.dim, batch.n_actions), memory=2, write=write, age=True,
                       seed=1)
    env = gym.make("ModeTag-Bspline-v0")
    obs, _ = env.reset(seed=seed)
    policy.reset(env.unwrapped, obs)
    np.testing.assert_array_equal(policy.features, x0)
    for _ in range(100):
        move = policy.act(obs)
        joint = policy.last_action
        assert move == joint % 4
        obs, _, te, tr, _ = env.step(move)
        x, _, bte, btr, final_x, _ = batch.step([joint])
        assert (te, tr) == (bool(bte[0]), bool(btr[0]))
        if te:
            break
        policy.update(move, obs)
        np.testing.assert_array_equal(policy.features, final_x[0] if tr else x[0])
        if tr:
            break


def test_memory_train_checkpoint_and_evaluate(tmp_path):
    cfg = PPOConfig(total_steps=256, num_envs=2, num_steps=64, num_minibatches=2)
    path = train("ModeTag-A-v0", seed=0, cfg=cfg, run_dir=str(tmp_path / "run"), val_every=1,
                 val_episodes=2, verbose=False, memory=2, write="learned", age=True)
    policy = PPOPolicy.load(path)
    assert (policy.memory, policy.write, policy.age) == (2, "learned", True)
    assert policy.model.n_actions == 8
    records, _ = evaluate(policy, policy.env_id, seeds=EVAL_SEEDS[:3])
    assert len(records) == 3 and policy.write_counts()["steps"] > 0
    header = open(tmp_path / "run" / "progress.csv").readline()
    assert "write_given_visible" in header


def test_rel_offsets_point_from_robot_to_opponent():
    from ppo.memory import MemoryFeaturizer
    env = gym.make("ModeTag-A-v0")
    base = env.unwrapped
    c = base.grid.index
    o, _ = env.reset(seed=0, options={"robot": c(2, 3), "opponent": c(2, 8), "mode": 0})
    f = Featurizer(base, 1, rel=True)
    x = f.reset(o)                                   # same column: visible
    assert f.dim == 201 + 3
    np.testing.assert_allclose(x[-3:], [1.0, 0.0, 5 / 9], rtol=1e-6)
    o, _ = env.reset(seed=0, options={"robot": c(2, 3), "opponent": c(7, 8), "mode": 0})
    np.testing.assert_array_equal(f.reset(o)[-3:], 0.0)          # hidden: unknown

    # memory: slot offsets are measured from the robot's *current* cell
    o, _ = env.reset(seed=0, options={"robot": c(2, 3), "opponent": c(2, 8), "mode": 0})
    m = MemoryFeaturizer(base, 2, "auto", age=False, rel=True)
    m.reset(o)
    robot_before = m.base.robot
    opp_seen = m.base.opp
    o, _, te, _, _ = env.step(3)                     # move right; sighting is written
    assert not te
    x = m.step(o)
    (rx, ry), (ox, oy) = base.grid.coords[m.base.robot], base.grid.coords[opp_seen]
    assert m.base.robot != robot_before
    np.testing.assert_allclose(x[-6:-3], [1.0, (ox - rx) / 9, (oy - ry) / 9], rtol=1e-6)
    np.testing.assert_array_equal(x[-3:], 0.0)       # second slot still empty


def test_rel_sign_and_dist_keep_only_direction_or_size():
    from ppo.memory import MemoryFeaturizer
    from ppo.train import variant_name
    from ppo.wrappers import rel_mode
    env = gym.make("ModeTag-A-v0")
    base = env.unwrapped
    c = base.grid.index
    o, _ = env.reset(seed=0, options={"robot": c(2, 3), "opponent": c(2, 8), "mode": 0})
    f = Featurizer(base, 1, rel="sign")
    assert f.dim == 201 + 3
    np.testing.assert_array_equal(f.reset(o)[-3:], [1.0, 0.0, 1.0])
    f = Featurizer(base, 1, rel="dist")
    assert f.dim == 201 + 2
    np.testing.assert_allclose(f.reset(o)[-2:], [1.0, 5 / 18], rtol=1e-6)
    o, _ = env.reset(seed=0, options={"robot": c(2, 3), "opponent": c(7, 8), "mode": 0})
    np.testing.assert_array_equal(f.reset(o)[-2:], 0.0)           # hidden: unknown
    assert MemoryFeaturizer(base, 2, "auto", age=True, rel="dist").dim == (201 + 2) * 3 + 2 + 2 * 2
    # old checkpoints stored rel=True: same features and run name as "offset"
    assert rel_mode(True) == "offset" and rel_mode(False) == ""
    assert variant_name(1, False, rel=True) == variant_name(1, False, rel="offset") == "k1_rel"
    assert variant_name(1, False, 2, "auto", True, "sign") == "m2_auto_age_sign"
    with pytest.raises(ValueError):
        rel_mode("angle")


@pytest.mark.parametrize("memory,write,rel", [(0, "learned", True), (2, "learned", True),
                                              (2, "auto", True), (0, "learned", "sign"),
                                              (2, "auto", "dist"), (2, "learned", "sign")])
def test_rel_training_and_evaluation_agree(memory, write, rel):
    batch = EnvBatch("ModeTag-A-v0", None, 1, 1, False, run_seed=4, memory=memory,
                     write=write, age=True, rel=rel)
    x0 = batch.reset()[0]
    torch.manual_seed(0)
    policy = PPOPolicy(ActorCritic(batch.dim, batch.n_actions), memory=memory, write=write,
                       age=True, rel=rel, seed=2)
    env = gym.make("ModeTag-A-v0")
    obs, _ = env.reset(seed=batch.seeds_used[0])
    policy.reset(env.unwrapped, obs)
    np.testing.assert_array_equal(policy.features, x0)
    for _ in range(100):
        move = policy.act(obs)
        obs, _, te, tr, _ = env.step(move)
        x, _, _, _, final_x, _ = batch.step([policy.last_action])
        if te:
            break
        policy.update(move, obs)
        np.testing.assert_array_equal(policy.features, final_x[0] if tr else x[0])
        if tr:
            break


def test_sampled_policy_is_reproducible():
    model = ActorCritic(input_dim(100, 1, False), 4)
    out = []
    for _ in range(2):
        records, _ = evaluate(PPOPolicy(model, seed=5), "ModeTag-A-v0", seeds=EVAL_SEEDS[:5])
        out.append([r["length"] for r in records])
    assert out[0] == out[1]


def test_results_table_describes_variants():
    from ppo.table import RUN_FILE, describe
    assert describe("k1")[:2] == ("none", "none")
    assert describe("k4_rel")[:2] == ("offset", "4 frames stacked")
    assert describe("k1_t")[:2] == ("time step", "none")
    assert describe("m2_auto_age_sign")[:2] == ("sign", "2-slot memory (auto write) + age")
    assert describe("m4_learned")[:2] == ("none", "4-slot memory (learned write)")
    m = RUN_FILE.match("ModeTag-Bspline-v0_m2_auto_age_dist_s2_greedy.csv")
    assert (m["env"], m["variant"], m["seed"], m["action"]) == (
        "ModeTag-Bspline-v0", "m2_auto_age_dist", "2", "greedy")
    m = RUN_FILE.match("ModeTag-A-v0_pm0.3_po0.8_m2_auto_age_sign_s1_sample.csv")
    assert (m["env"], m["tag"], m["variant"]) == ("ModeTag-A-v0", "pm0.3_po0.8", "m2_auto_age_sign")
    m = RUN_FILE.match("ModeTag-Spread-v0_w0.01_k1_s0_sample.csv")
    assert (m["env"], m["tag"], m["variant"]) == ("ModeTag-Spread-v0", "w0.01", "k1")
    assert RUN_FILE.match("ModeTag-A-v0_k1_s0_sample.csv")["tag"] is None


def test_run_names_carry_env_settings():
    from ppo.envs import env_settings, parse_run_tag, run_tag
    from ppo.train import run_name
    assert run_name("ModeTag-A-v0", None, "k1", 0) == "ModeTag-A-v0_k1_s0"      # unchanged
    assert run_name("ModeTag-A-v0", {"p_o": 0.3, "p_m": 0.9}, "k1", 2) == "ModeTag-A-v0_pm0.9_po0.3_k1_s2"
    for kw in ({"p_m": 0.3}, {"eps_spread": 0.01}, {"flee_p": 0.6, "p_o": 0.5}):
        assert parse_run_tag(run_tag(kw)) == kw
    s = env_settings("ModeTag-Spread-v0", {"eps_spread": 2.0})
    assert (s["p_m"], s["p_o"], s["observation"], s["eps_spread"]) == (0.9, 0.8, "radius", 2.0)
    assert env_settings("ModeTag-A-v0", {"p_m": 0.3})["eps_spread"] is None


def test_spread_env_radius_is_4_plus_w_times_bspline():
    radii = {}
    for w in (0, 0.01, 1, 4):
        env = gym.make("ModeTag-Spread-v0", eps_spread=w).unwrapped
        env.reset(seed=EVAL_SEEDS[3])
        radii[w] = env.realization["eps"].copy()
        start = (env.robot, env.opponent)
        if w == 0:
            start0 = start
        assert start == start0                       # same episode, only the radius differs
    np.testing.assert_allclose(radii[0], 4.0)
    shape = (radii[4] - 4) / 4
    assert np.all(np.abs(shape) <= 1 + 1e-9) and shape.std() > 0.1
    np.testing.assert_allclose(radii[1], 4 + shape, rtol=1e-9)
    # w = 0.01 and w = 1 give the same visibility on the integer distances (Tri's note)
    np.testing.assert_array_equal(np.floor(radii[0.01]), np.floor(radii[1]))


def test_team_sheet_from_a_tiny_run(tmp_path):
    from ppo.evaluate_ppo import main as evaluate_main
    from ppo.table import main as table_main
    cfg = PPOConfig(total_steps=256, num_envs=2, num_steps=64, num_minibatches=2)
    runs = tmp_path / "runs"
    for seed in (0, 1):
        train("ModeTag-A-v0", {"p_m": 0.3}, seed=seed, cfg=cfg, val_every=1, val_episodes=2,
              verbose=False, run_dir=str(runs / f"ModeTag-A-v0_pm0.3_k1_s{seed}"))
    res = tmp_path / "results"
    evaluate_main([str(runs / "*" / "model.pt"), "--episodes", "4", "--action", "sample",
                   "--out-dir", str(res / "ppo" / "team")])
    out = tmp_path / "sheets"
    table_main(["--format", "sheet", "--results", str(res), "--runs", str(runs), "--out", str(out)])
    lines = (out / "team_k1.tsv").read_text().splitlines()
    title, header, row = [ln.split("	") for ln in lines[:3]]
    assert title[header.index("episodes")] == "PPO (original)"
    r = dict(zip(header, row))
    assert (r["Exp class"], r["run"], r["p_m"], r["p_o"], r["observation type"], r["eps_spread"],
            r["flee_p"]) == ("Varying pm", "ppo_pm0.3_po0.8", "0.3", "0.8", "row_col", "N/A", "N/A")
    assert r["episodes"] == "4.0" and r["env_steps_to_converge"] != ""
    assert "Notes" in lines


def test_flee_env_uses_tris_opponent_and_trains(tmp_path):
    from ppo.envs import FLEE_SCRIPT, env_settings, run_tag
    if not FLEE_SCRIPT.exists():
        pytest.skip("scripts/opponent_difficulty.py (Tri's flee opponent) not in this checkout")
    env = gym.make("ModeTag-Flee-v0", flee_p=0.6).unwrapped
    assert type(env).__name__ == "ReactiveModeTagEnv" and env.opponent_policy.p == 0.6
    assert env.observation == "row_col"
    # flee_p = 1: the opponent never ends a step closer to where the robot was
    env = gym.make("ModeTag-Flee-v0", flee_p=1.0).unwrapped
    env.reset(seed=EVAL_SEEDS[0])
    for _ in range(30):
        r, o = env.robot, env.opponent
        _, _, te, tr, _ = env.step(0)
        if te or tr:
            break
        assert env._dist[r, env.opponent] >= env._dist[r, o]
    s = env_settings("ModeTag-Flee-v0", {"flee_p": 0.6})
    assert (s["flee_p"], s["observation"], s["p_m"], s["p_o"]) == (0.6, "row_col", 0.9, 0.8)
    assert run_tag({"flee_p": 0.6}) == "flee0.6"
    cfg = PPOConfig(total_steps=256, num_envs=2, num_steps=64, num_minibatches=2)
    path = train("ModeTag-Flee-v0", {"flee_p": 0.6}, seed=0, cfg=cfg, run_dir=str(tmp_path / "r"),
                 val_every=1, val_episodes=2, verbose=False)
    policy = PPOPolicy.load(path)
    _, s = evaluate(policy, policy.env_id, EVAL_SEEDS[:3], env_kwargs=policy.env_kwargs)
    assert policy.env_kwargs == {"flee_p": 0.6} and 0 <= s["tagged"] <= 1
