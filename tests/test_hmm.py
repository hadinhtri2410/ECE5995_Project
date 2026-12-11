import numpy as np
import pytest

from hmm import TagHMM, collect_trajectories
from tag_env import ModeTagEnv
from tag_env.mode_baselines import RandomPolicy


@pytest.fixture(scope="module")
def env():
    e = ModeTagEnv(p_o=0.8, p_m=0.9)
    e.reset(seed=0)
    return e


@pytest.fixture(scope="module")
def trajs(env):
    return collect_trajectories(env, RandomPolicy(0), range(1_000_000, 1_000_040))


@pytest.mark.parametrize("p_o,p_m", [(0.8, 0.9), (0.4, 0.6)])
def test_kernel_matches_env(p_o, p_m):
    e = ModeTagEnv(p_o=p_o, p_m=p_m)
    e.reset(seed=0)
    h = TagHMM(e, p_o, p_m)
    assert np.allclose(h.K, e.opponent_kernel(0))
    assert np.allclose(h.K.sum(1), 1.0)


def test_filter_matches_env_belief_update(env, trajs):
    h = TagHMM(env, 0.8, 0.9)
    for tr in trajs[:5]:
        b = h.initial_belief(tr["robot"][0], tr["obs"][0])
        be = env.initial_belief(tr["robot"][0], tr["obs"][0])
        assert np.allclose(b, be)
        for t in range(1, len(tr["obs"]) - 1):
            b = h.update(b, tr["robot"][t], tr["obs"][t], t)
            be = env.belief_update(be, tr["robot"][t], tr["obs"][t], t - 1)
            assert np.allclose(b, be)


def test_forward_backward_consistency(env, trajs):
    h = TagHMM(env, 0.8, 0.9)
    tr = max(trajs, key=lambda t: len(t["obs"]))
    gamma, alpha, beta, c, L, ll = h.forward_backward(tr)
    assert np.allclose(gamma.sum(1), 1.0)
    assert np.allclose(gamma[-1], alpha[-1])          # smoothing = filtering at t = T
    # the true hidden state always has positive smoothed probability
    assert np.all(gamma[np.arange(len(gamma)), tr["_hidden"]] > 0)
    assert np.isclose(ll, np.log(c).sum())


def test_viterbi_path_is_feasible(env, trajs):
    h = TagHMM(env, 0.8, 0.9)
    tr = max(trajs, key=lambda t: len(t["obs"]))
    path = h.viterbi(tr)
    L = h._likelihoods(tr)
    assert np.all(L[np.arange(len(path)), path] > 0)
    assert np.all(h.K[path[:-1], path[1:]] > 0)


def test_baum_welch_increases_likelihood_and_moves_towards_truth(env, trajs):
    h = TagHMM(env, 0.6, 0.7)
    res = h.baum_welch(trajs, iters=8)
    assert np.all(np.diff(res.log_likelihood) > -1e-6)   # EM never decreases log P(o)
    assert abs(res.p_o - 0.8) < abs(0.6 - 0.8)
    assert abs(res.p_m - 0.9) < abs(0.7 - 0.9)


def test_impossible_observation_resets_belief(env):
    h = TagHMM(env, 0.8, 0.9)
    robot = env.grid.index(0, 0)
    b = h.initial_belief(robot, env.grid.index(0, 5))     # seen at (0, 5)
    b2 = h.update(b, robot, env.grid.index(9, 0), t=1)    # "seen" 14 cells away next step
    assert h.last_reset
    assert b2.reshape(env.n_cells, 4)[env.grid.index(9, 0)].sum() == pytest.approx(1.0)


# ---------------------------------------------------------------- flee-aware / radius
def _flee_env(p=0.6):
    import os, sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))
    from opponent_difficulty import Flee, ReactiveModeTagEnv
    e = ReactiveModeTagEnv(Flee(p), p_o=0.8, p_m=0.9)
    e.reset(seed=0)
    return e


def test_flee_kernel_matches_simulator():
    """Monte-Carlo (opponent', mode') frequencies of the Flee env vs. K_x of the flee-aware HMM."""
    import tag_env
    env = _flee_env(0.6)
    h = TagHMM(env, 0.8, 0.9, p_f=0.6, flee=True)
    rng = np.random.default_rng(1)
    c = env.grid.index
    for robot, opp, mode in [(c(2, 2), c(5, 5), 3), (c(9, 0), c(9, 4), 0), (c(5, 5), c(0, 0), 1)]:
        state = tag_env.ModeTagState(robot, opp, mode)
        N = 30000
        counts = np.zeros(h.H)
        for _ in range(N):
            s2 = env.transition(state, 0, 0, rng)
            counts[s2.opponent * 4 + s2.mode] += 1
        K = h.kernel_at(robot)[opp * 4 + mode]
        assert np.abs(counts / N - K).max() < 0.01
        b = np.zeros(h.H); b[opp * 4 + mode] = 1.0
        assert np.allclose(h.predict(b, robot), K)


def test_flee_forward_backward_and_baum_welch():
    env = _flee_env(0.6)
    trajs = collect_trajectories(env, RandomPolicy(0), range(1_000_000, 1_000_060))
    h = TagHMM(env, 0.8, 0.9, p_f=0.6, flee=True)
    tr = max(trajs, key=lambda t: len(t["obs"]))
    gamma, alpha, *_ = h.forward_backward(tr)
    assert np.allclose(gamma[-1], alpha[-1])
    assert np.all(gamma[np.arange(len(gamma)), tr["_hidden"]] > 0)
    path = h.viterbi(tr)
    assert all(h.kernel_at(int(tr["robot"][t]))[path[t], path[t + 1]] > 0 for t in range(len(path) - 1))
    h2 = TagHMM(env, 0.6, 0.7, p_f=0.2, flee=True)
    res = h2.baum_welch(trajs, iters=10)
    assert np.all(np.diff(res.log_likelihood) > -1e-6)
    assert abs(res.p_f - 0.6) < abs(0.2 - 0.6)


def test_radius_sensor_never_reads_true_eps():
    env = ModeTagEnv(observation="radius", eps=4.0)
    env.reset(seed=0)
    with pytest.raises(ValueError):
        TagHMM(env)
    h = TagHMM(env, radius_range=(4, 4))       # w = 0: exactly the env's sensor
    x = env.grid.index(3, 3)
    for o in (env.UNSEEN, env.grid.index(3, 6)):
        assert np.allclose(h.likelihood(x, o, terminal=True), env.obs_likelihood(x, o, 0))
    h = TagHMM(env, radius_range=(0, 8))       # P(seen | d) = P(eps >= d), eps ~ U[0, 8]
    pv = h.likelihood(x, env.grid.index(3, 5), terminal=True).reshape(-1, 4)[:, 0]
    assert pv[env.grid.index(3, 5)] == pytest.approx(6 / 8)
