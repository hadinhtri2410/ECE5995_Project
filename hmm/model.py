"""Structured HMM over the ModeTag opponent (docs/HMM_Theory_and_Tag_Game_Implementation.md).

Hidden state  z = (y, m): opponent cell y in 0..n-1, mode m in {up, down, left, right};
              index h = y * 4 + m, so a 10 x 10 grid has 400 hidden states.
Exogenous     the robot cell x_t is observed. It enters the sensor O and, for a fleeing
              opponent, the motion model K. It is an input, not part of z (an
              input-output HMM when K depends on it).
Parameters    psi = (p_o, p_m, p_f):
  mu(z)       uniform over cells != robot and over modes, before conditioning on o_0
  K_x(z'|z)   D_x(y' | y, m) * M(m' | m)   (the opponent moves, then the mode switches)
              D_x = (1 - p_f) * Dmode + p_f * Away_x
              Dmode: the mode direction w.p. p_o, each of the other three directions and
                     "stay" w.p. (1 - p_o) / 4, walls mean stay (the env's ModeTag rule)
              Away_x: uniform over the moves whose landing cell is farthest (Manhattan)
                     from the robot cell x_t (the Flee rule of scripts/opponent_difficulty.py)
              Mode-walk model: p_f = 0 (the opponent ignores the robot).
              Flee-aware model: p_f is a free parameter, learned by Baum-Welch.
  O(o|z,x)    "row_col": deterministic, o = y if y shares x's row or column, else UNSEEN.
              "radius": the robot does not know eps(t); it assumes eps ~ U[lo, hi], so
                     P(seen | d) = P(eps >= d), P(unseen | d) = P(eps < d), d = d(x, y).
              A non-terminal step also says "not captured" (y != x).

Operations
  filter: initial_belief / predict / correct / update   online b_t = P(z_t | o_0:t)
  forward_backward(traj)                                 smoothed gamma_t, log P(o_0:T)
  viterbi(traj)                                          most likely hidden path
  baum_welch(trajs)                                      EM fit of (p_o, p_m[, p_f])

A trajectory is a dict with int arrays ``robot`` (x_0..x_T), ``obs`` (o_0..o_T, UNSEEN =
n_cells) and a bool ``captured`` (True if the last step ended in a capture).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

N_MODES = 4


@dataclass
class FitResult:
    p_o: float
    p_m: float
    p_f: float = 0.0
    log_likelihood: list = field(default_factory=list)   # per EM iteration, before update
    history: list = field(default_factory=list)          # (p_o, p_m, p_f) per iteration
    iterations: int = 0


class TagHMM:
    """Structured HMM with parameters (p_o, p_m, p_f) on the geometry of a ModeTagEnv.

    flee=False: mode-walk model (p_f fixed at 0).
    flee=True:  flee-aware model; p_f is used and learned.
    radius_range=(lo, hi): required when env.observation == "radius" (the HMM never reads
    the simulator's eps(t)).
    """

    def __init__(self, env, p_o: float = 0.8, p_m: float = 0.9, p_f: float = 0.0,
                 flee: bool = False, radius_range=None):
        self.env = env
        self.n = n = env.n_cells
        self.H = n * N_MODES
        self.UNSEEN = env.UNSEEN
        self.flee = flee
        move_stay = np.concatenate([env.grid.move, np.arange(n)[:, None]], axis=1)   # [n, 5]
        # F[y, m, y'] = 1 if the mode-direction move takes y to y'
        # G[y, y']    = number of the 5 commands (4 dirs + stay) that take y to y'
        self._F = np.zeros((n, N_MODES, n))
        self._G = np.zeros((n, n))
        for y in range(n):
            for d in range(5):
                self._G[y, move_stay[y, d]] += 1
            for m in range(N_MODES):
                self._F[y, m, move_stay[y, m]] = 1.0
        # Away[x, y, y'] = P(y' | y, flee from robot x)
        dist = env.grid.distance("manhattan")
        self._away = np.zeros((n, n, n))
        for x in range(n):
            for y in range(n):
                s = dist[x, move_stay[y]]
                best = s >= s.max() - 1e-9
                np.add.at(self._away[x, y], move_stay[y][best], 1.0 / best.sum())

        # sensor
        self.observation = env.observation
        if self.observation == "row_col":
            self._pvis = env._same_line.astype(float)                       # [x, y]
        else:
            if radius_range is None:
                raise ValueError("radius observation needs radius_range=(lo, hi): the HMM "
                                 "must not read the simulator's eps(t)")
            lo, hi = map(float, radius_range)
            d = env._dist                                                   # [x, y]
            if hi - lo < 1e-9:
                self._pvis = (d <= lo + 1e-9).astype(float)
            else:
                self._pvis = np.clip((hi - d) / (hi - lo), 0.0, 1.0)
        self.radius_range = radius_range
        self.set_params(p_o, p_m, p_f)

    # ----------------------------------------------------------------- parameters
    def set_params(self, p_o: float, p_m: float, p_f: float = 0.0) -> None:
        self.p_o, self.p_m = float(p_o), float(p_m)
        self.p_f = float(p_f) if self.flee else 0.0
        self.Dmode = self.position_kernel(self.p_o)
        self.M = self.mode_matrix(self.p_m)
        self.K = self.kernel(self.p_o, self.p_m)        # mode-walk part (p_f = 0) as [H, H]
        self._kcache = {}

    def position_kernel(self, p_o: float) -> np.ndarray:
        """Dmode[y, m, y'] = P(y' | y, m) for the mode walk. The mode direction is one of the
        5 commands, so the mass of the other four is G - F."""
        q = (1.0 - p_o) / 4.0
        return p_o * self._F + q * (self._G[:, None, :] - self._F)

    @staticmethod
    def mode_matrix(p_m: float) -> np.ndarray:
        M = np.full((N_MODES, N_MODES), (1.0 - p_m) / 3.0)
        np.fill_diagonal(M, p_m)
        return M

    def kernel(self, p_o: float, p_m: float) -> np.ndarray:
        """Mode-walk K[h, h'] = Dmode(y' | y, m) M(m' | m), rows sum to 1."""
        D, M = self.position_kernel(p_o), self.mode_matrix(p_m)
        return (D[:, :, :, None] * M[None, :, None, :]).reshape(self.H, self.H)

    def D_at(self, robot: int) -> np.ndarray:
        """D_x[y, m, y'] for the step leaving robot cell x = ``robot``."""
        if self.p_f == 0.0:
            return self.Dmode
        return (1.0 - self.p_f) * self.Dmode + self.p_f * self._away[robot][:, None, :]

    def kernel_at(self, robot: int) -> np.ndarray:
        """Full K_x[h, h'] (cached per robot cell; used by Viterbi)."""
        if self.p_f == 0.0:
            return self.K
        if robot not in self._kcache:
            D = self.D_at(robot)
            self._kcache[robot] = (D[:, :, :, None] * self.M[None, :, None, :]).reshape(self.H, self.H)
        return self._kcache[robot]

    # ------------------------------------------------------------------ sensor
    def likelihood(self, robot: int, obs: int, t: int = 0, terminal: bool = False) -> np.ndarray:
        """O(o | z, x) as a vector over z. A non-terminal observation also rules out the
        robot's own cell (the opponent would have been caught)."""
        pv = self._pvis[robot]
        if obs == self.UNSEEN:
            like = 1.0 - pv
        else:
            like = np.zeros(self.n)
            like[obs] = pv[obs]
        if not terminal:
            like = like.copy()
            like[robot] = 0.0
        return np.repeat(like, N_MODES)

    # ------------------------------------------------------------------ filtering
    def prior(self) -> np.ndarray:
        return np.full(self.H, 1.0 / self.H)

    def initial_belief(self, robot: int, obs: int) -> np.ndarray:
        """b_0 = normalise(mu * O(o_0 | ., x_0))."""
        return self.correct(self.prior(), robot, obs, t=0)

    def predict(self, b: np.ndarray, robot: int | None = None) -> np.ndarray:
        """b^-_{t+1}(z') = sum_z K_{x_t}(z' | z) b_t(z); ``robot`` is x_t (needed only by
        the flee-aware model)."""
        if self.p_f == 0.0:
            return b @ self.K
        B = b.reshape(self.n, N_MODES)
        Y = np.einsum("ym,ymz->zm", B, self.D_at(robot))     # [y', m] after the move
        return (Y @ self.M).ravel()

    def correct(self, b_pred: np.ndarray, robot: int, obs: int, t: int = 0,
                terminal: bool = False) -> np.ndarray:
        """b_{t+1} = O * b^- / sum(O * b^-). If the model calls the observation impossible
        (possible when the true opponent differs from the model), restart from the
        observation alone. ``self.last_reset`` records whether that happened."""
        like = self.likelihood(robot, obs, t, terminal)
        post = like * b_pred
        z = post.sum()
        self.last_reset = z <= 0
        if self.last_reset:
            post, z = like, like.sum()
        return post / z

    def update(self, b: np.ndarray, robot: int, obs: int, t: int = 0,
               terminal: bool = False, prev_robot: int | None = None) -> np.ndarray:
        """One filter step: predict with x_t = ``prev_robot``, then correct with o_{t+1}
        seen from x_{t+1} = ``robot``."""
        return self.correct(self.predict(b, prev_robot), robot, obs, t, terminal)

    def summarize(self, b: np.ndarray):
        """(P over opponent cells [n], P over modes [4]): marginals of the belief."""
        B = b.reshape(self.n, N_MODES)
        return B.sum(1), B.sum(0)

    # --------------------------------------------------------------- offline passes
    def _likelihoods(self, traj) -> np.ndarray:
        robot, obs = np.asarray(traj["robot"]), np.asarray(traj["obs"])
        T = len(obs) - 1
        return np.stack([self.likelihood(int(robot[t]), int(obs[t]), t,
                                         terminal=bool(traj["captured"]) and t == T)
                         for t in range(T + 1)])

    def _back(self, robot: int, v: np.ndarray) -> np.ndarray:
        """sum_z' K_x(z' | z) v(z')  as a vector over z."""
        if self.p_f == 0.0:
            return self.K @ v
        V = v.reshape(self.n, N_MODES) @ self.M.T                  # [y', m]
        return np.einsum("ymz,zm->ym", self.D_at(robot), V).ravel()

    def forward_backward(self, traj):
        """Scaled forward-backward.

        alpha_hat_t(z) = P(z_t | o_0:t) (the filter), c_t = P(o_t | o_0:t-1),
        beta_hat_t(z)  = P(o_t+1:T | z_t) / prod_{s>t} c_s.
        Returns (gamma [T+1, H], alpha_hat, beta_hat, c, likelihoods L, log P(o_0:T)).
        gamma_t(z) = alpha_hat_t(z) beta_hat_t(z) = P(z_t | o_0:T).
        """
        L = self._likelihoods(traj)
        robot = np.asarray(traj["robot"])
        T1 = len(L)
        alpha = np.empty((T1, self.H))
        c = np.empty(T1)
        a = self.prior() * L[0]
        c[0] = a.sum()
        alpha[0] = a / c[0]
        for t in range(1, T1):
            a = self.predict(alpha[t - 1], int(robot[t - 1])) * L[t]
            c[t] = a.sum()
            if c[t] <= 0:
                raise ValueError(f"observation at step {t} has zero probability under the model")
            alpha[t] = a / c[t]
        beta = np.empty((T1, self.H))
        beta[-1] = 1.0
        for t in range(T1 - 2, -1, -1):
            beta[t] = self._back(int(robot[t]), L[t + 1] * beta[t + 1]) / c[t + 1]
        gamma = alpha * beta
        gamma /= gamma.sum(1, keepdims=True)          # exact up to round-off
        return gamma, alpha, beta, c, L, float(np.log(c).sum())

    def log_likelihood(self, traj) -> float:
        return self.forward_backward(traj)[-1]

    def viterbi(self, traj) -> np.ndarray:
        """Most likely hidden path argmax_z P(z_0:T | o_0:T), as indices h = y * 4 + m."""
        L = self._likelihoods(traj)
        robot = np.asarray(traj["robot"])
        with np.errstate(divide="ignore"):
            logL = np.log(L)
        T1 = len(L)
        delta = np.log(self.prior()) + logL[0]
        back = np.empty((T1, self.H), dtype=np.int64)
        for t in range(1, T1):
            with np.errstate(divide="ignore"):
                logK = np.log(self.kernel_at(int(robot[t - 1])))
            scores = delta[:, None] + logK                   # [z, z']
            back[t] = scores.argmax(0)
            delta = scores[back[t], np.arange(self.H)] + logL[t]
        path = np.empty(T1, dtype=np.int64)
        path[-1] = int(delta.argmax())
        for t in range(T1 - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        return path

    # ------------------------------------------------------------------ Baum-Welch
    def expected_counts(self, traj):
        """E-step for one trajectory, without storing xi_t.

        xi_t(z, z') = alpha_hat_t(z) K_{x_t}(z, z') L_{t+1}(z') beta_hat_{t+1}(z') / c_{t+1}.
        The opponent's move has a latent "rule": flee (p_f), follow the mode
        ((1 - p_f) p_o) or another mode-walk command. The structured M-step needs
          n_steps  = sum xi                        (= T)
          n_flee   = sum xi * P(rule = flee         | z, z', x_t)
          n_follow = sum xi * P(rule = follow mode  | z, z', x_t)
          n_keep   = sum xi * [m' = m]
        A displacement alone does not identify the rule (walls, or a flee move that is also
        the mode direction), so these are expected, fractional counts.
        """
        gamma, alpha, beta, c, L, ll = self.forward_backward(traj)
        robot = np.asarray(traj["robot"])
        T, n = len(L) - 1, self.n
        if T == 0:
            return np.array([0.0, 0.0, 0.0, 0.0, ll])
        # Per step t: xi_t summed over m' is  X_t[y, m, y'] = a_t[y, m] D_t[y, m, y'] wM_t[y', m]
        # with a_t = alpha_hat_t, w_t = L_{t+1} beta_hat_{t+1} / c_{t+1}, wM_t = w_t M^T.
        # X_t * P(rule | y, m, y') = a_t wM_t * (that rule's share of D_t), so no division.
        # D_t = (1 - p_f) Dmode + p_f Away_{x_t} is linear, so sum over t first.
        a = alpha[:-1].reshape(T, n, N_MODES)
        w = (L[1:] * beta[1:]).reshape(T, n, N_MODES) / c[1:, None, None]
        wM = w @ self.M.T                                          # [t, y', m]
        aT = a.transpose(2, 1, 0)                                   # [m, y, t]
        AW = (aT @ wM.transpose(2, 0, 1)).transpose(1, 0, 2)       # sum_t a_t wM_t   [y, m, y']
        AWk = (aT @ w.transpose(2, 0, 1)).transpose(1, 0, 2)       # same, mode kept (m' = m)
        Dm = (1.0 - self.p_f) * self.Dmode
        n_steps = (AW * Dm).sum()
        n_follow = (1.0 - self.p_f) * self.p_o * (AW * self._F).sum()
        n_keep = (AWk * Dm).sum()
        n_flee = 0.0
        if self.p_f > 0.0:
            away = self._away[robot[:-1]]                          # [t, y, y']
            n_flee = self.p_f * ((a @ wM.transpose(0, 2, 1)) * away).sum()      # [t, y, y']
            n_keep += self.p_f * ((a @ w.transpose(0, 2, 1)) * away).sum()
            n_steps += n_flee
        n_keep *= self.p_m
        return np.array([n_steps, n_flee, n_follow, n_keep, ll])

    def baum_welch(self, trajs, iters: int = 50, tol: float = 1e-4, verbose: bool = False) -> FitResult:
        """EM on (p_o, p_m[, p_f]). Each iteration: E-step on every trajectory, then
        p_f = E[#flee] / E[#steps], p_o = E[#follow] / E[#mode-walk steps],
        p_m = E[#mode kept] / E[#steps]."""
        res = FitResult(self.p_o, self.p_m, self.p_f)
        for it in range(iters):
            n_steps, n_flee, n_follow, n_keep, ll = sum(self.expected_counts(tr) for tr in trajs)
            res.log_likelihood.append(float(ll))
            res.history.append((self.p_o, self.p_m, self.p_f))
            p_f = n_flee / n_steps if self.flee else 0.0
            p_o = n_follow / (n_steps - n_flee)
            p_m = n_keep / n_steps
            if verbose:
                print(f"  iter {it:2d}  logL {ll:12.2f}  p_o {self.p_o:.4f} -> {p_o:.4f}  "
                      f"p_m {self.p_m:.4f} -> {p_m:.4f}"
                      + (f"  p_f {self.p_f:.4f} -> {p_f:.4f}" if self.flee else ""), flush=True)
            done = max(abs(p_o - self.p_o), abs(p_m - self.p_m), abs(p_f - self.p_f)) < tol
            self.set_params(p_o, p_m, p_f)
            res.iterations = it + 1
            if done:
                break
        res.p_o, res.p_m, res.p_f = self.p_o, self.p_m, self.p_f
        return res


# --------------------------------------------------------------------- data
def collect_trajectories(env, policy, seeds):
    """Roll out ``policy`` (tag_env.evaluation.Policy) and keep only what the robot sees:
    robot cells, opponent observations and whether the episode ended in a capture.
    True hidden states are kept under ``_hidden`` for evaluation only."""
    from tag_env.evaluation import obs_to_index

    out = []
    n1 = env.n_cells + 1
    for seed in seeds:
        obs, info = env.reset(seed=int(seed))
        policy.reset(env, obs)
        robots, opps, hidden = [], [], []

        def record(o, inf):
            r, y = divmod(obs_to_index(env, o), n1)
            robots.append(r)
            opps.append(y)
            hidden.append(inf["hidden_index"])

        record(obs, info)
        while True:
            a = int(policy.act(obs))
            obs, _, term, trunc, info = env.step(a)
            record(obs, info)
            if term or trunc:
                break
            policy.update(a, obs)
        out.append(dict(robot=np.array(robots), obs=np.array(opps), captured=bool(term),
                        _hidden=np.array(hidden)))
    return out
