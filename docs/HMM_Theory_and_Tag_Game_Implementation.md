---
title: "Hidden Markov Models (HMM)"
subtitle: "Theory, Bayesian Filtering, Baum-Welch Training, and Tag-Game Implementation"
date: "December 2026"
geometry: margin=0.78in
fontsize: 10.5pt
mainfont: "DejaVu Serif"
colorlinks: true
linkcolor: NavyBlue
header-includes:
 - \usepackage{amsmath,amssymb}
 - \usepackage{booktabs}
 - \usepackage{xcolor}
 - \definecolor{NavyBlue}{RGB}{24,65,111}
 - \usepackage{fancyhdr}
 - \pagestyle{fancy}
 - \fancyhf{}
 - \fancyhead[L]{\small HMM Theory and Tag-Game Implementation}
 - \fancyhead[R]{\small ECE 595}
 - \fancyfoot[C]{\thepage}
 - \setlength{\headheight}{14pt}
---

# Overview

A **Hidden Markov Model (HMM)** estimates an unobservable state by combining (i) how hidden states evolve, (ii) which observations each hidden state might generate, and (iii) the observation history. For the Tag game, the central question is:

> Given everything the robot has observed, where is the opponent likely to be, and which movement mode is it likely to follow?

Unlike an RNN, which learns an unrestricted hidden vector, an HMM explicitly maintains a **probability distribution over possible hidden states**.

# 1. Hidden states and observations

Let the opponent's hidden movement mode be

$$m_t\in\{U,D,L,R\}.$$

If the opponent is seen moving right, this increases the probability that its mode is Right, but does not prove it: motion can be noisy. A mode belief is

$$b_t(m)=P(m_t=m\mid o_{0:t}).$$

For example, $b_t=[0.08,0.05,0.07,0.80]$ assigns an 80% probability to Right, in the order Up, Down, Left, Right.

## Two HMM assumptions

**Markov property:** the next hidden state depends only on the current hidden state:

$$P(z_{t+1}\mid z_{0:t})=P(z_{t+1}\mid z_t).$$

**Conditional independence of observations:** once the current hidden state is given, earlier states and observations do not directly affect the current observation:

$$P(o_t\mid z_{0:t},o_{0:t-1})=P(o_t\mid z_t).$$

In Tag, the sensor also depends on the *observed* robot position $x_t$, so the likelihood is more precisely $P(o_t\mid z_t,x_t)$.

$$
\underbrace{z_0\longrightarrow z_1\longrightarrow z_2\longrightarrow z_3}_{\text{hidden-state Markov chain}}
\qquad\text{with } z_t\longrightarrow o_t \text{ at each step}.
$$

# 2. Three HMM components

A discrete HMM is described by

$$\boxed{\lambda=(\mu,K,O)}$$

| Component | Definition | Tag-game meaning |
|:--|:--|:--|
| Initial distribution | $\mu(z)$ | Initial opponent position and mode |
| Transition model | $K(z'\mid z)$ | Opponent movement and mode switching |
| Observation likelihood | $O(o\mid z,x)$ | Visible position or `UNSEEN` |

For a 10-by-10 grid with four hidden movement modes, define

$$z_t=(y_t,m_t),\quad y_t\in\{0,\ldots,99\},\quad m_t\in\{U,D,L,R\}.$$

There are $100\cdot4=\boxed{400}$ hidden states. With a uniform starting distribution, $\mu(y,m)=1/400$ before the initial observation.

## Mode transition

Define $p_m=P(m_{t+1}=m_t)$. The four-mode transition matrix is

$$M=\begin{bmatrix}p_m&q&q&q\\q&p_m&q&q\\q&q&p_m&q\\q&q&q&p_m\end{bmatrix},\qquad q=\frac{1-p_m}{3}.$$

For $p_m=0.9$, the mode stays unchanged with probability $0.9$ and switches to each other mode with probability approximately $0.0333$.

## Position transition

Define $p_o$ as the probability of using the current mode as the preferred movement, with the remaining probability spread equally over staying or the four direction options as specified by the environment's sampling rule. In the project specification, the *preferred direction's total sampled-command probability* is

$$p_o+\frac{1-p_o}{4}.$$

For $p_o=0.8$ this equals $0.85$; each of the other three directions and staying receives $0.05$. Moves that cross a grid boundary result in staying put. Consequently, resulting-position probabilities need to aggregate command probabilities at boundaries.

When movement uses the old mode and mode switching occurs after movement, the joint hidden-state kernel is

$$\boxed{K((y',m')\mid(y,m))=D(y'\mid y,m)\,M(m'\mid m).}$$

## Observation model

For **Experiment A**, the opponent is visible if it shares the robot's row or column. Otherwise, the observation is `UNSEEN`. The sensor likelihood is deterministic when the state and robot position are specified. A probabilistic sensor could instead assign a nonzero miss-detection probability.

# 3. Online inference: Bayesian filtering

The belief is the conditional probability of each hidden state given the observations available so far:

$$\boxed{b_t(z)=P(z_t=z\mid o_{0:t},x_{0:t},a_{0:t-1}).}$$

Each timestep has **prediction** and **correction**.

## Step 1: Predict

$$\boxed{b^-_{t+1}(z')=\sum_z K(z'\mid z)b_t(z).}$$

This averages over every possible current state and transition. It uses the dynamics model but not the next observation.

## Step 2: Correct with Bayes' rule

After receiving $o_{t+1}$ and the known robot position $x_{t+1}$,

$$\boxed{b_{t+1}(z')=\frac{O(o_{t+1}\mid z',x_{t+1})b^-_{t+1}(z')}{\sum_{\tilde z}O(o_{t+1}\mid\tilde z,x_{t+1})b^-_{t+1}(\tilde z)}.}$$

The numerator is **prior prediction multiplied by observation likelihood**; the denominator normalizes the belief to sum to one. Even an `UNSEEN` observation is informative: it rules out positions that should have been visible under a deterministic sensor model.

# 4. Numerical example: one complete HMM update

For illustration, simplify to two modes, Right and Left. Suppose the current belief is

$$b_t=\begin{bmatrix}0.6\\0.4\end{bmatrix},\qquad M=\begin{bmatrix}0.9&0.1\\0.1&0.9\end{bmatrix}.$$

**Prediction:**

$$b^-_{t+1}=M^Tb_t=\begin{bmatrix}0.58\\0.42\end{bmatrix}.$$

Now observe a rightward movement, with illustrative likelihoods

$$P(o=\text{rightward}\mid m=R)=0.8,\quad P(o=\text{rightward}\mid m=L)=0.2.$$

**Correction:** multiply probabilities and normalize:

$$\tilde b_{t+1}=\begin{bmatrix}0.58(0.8)\\0.42(0.2)\end{bmatrix}=\begin{bmatrix}0.464\\0.084\end{bmatrix},\qquad C=0.548.$$

$$\boxed{b_{t+1}=\begin{bmatrix}0.464/0.548\\0.084/0.548\end{bmatrix}\approx\begin{bmatrix}0.847\\0.153\end{bmatrix}.}$$

| Stage | $P(R)$ | $P(L)$ |
|:--|--:|--:|
| Prior belief | 0.600 | 0.400 |
| Transition prediction | 0.580 | 0.420 |
| Posterior after observation | 0.847 | 0.153 |

**Crucial distinction:** this computation updates a *belief*, not a neural-network weight or HMM parameter. The transition and observation probabilities were assumed known for this example.

# 5. Learning model parameters vs estimating hidden states

| Operation | What is updated? | Question answered |
|:--|:--|:--|
| Filtering | $b_t$ | Which hidden state is likely *now*? |
| Parameter learning | $\psi$ (e.g., $p_o,p_m$) | How does this environment behave? |

If the transition and sensor models are known, **filtering needs no training**. To obtain them from observation trajectories with unknown hidden states, use the **Baum-Welch** algorithm, a form of expectation-maximization (EM).

# 6. Baum-Welch: learning with latent-state uncertainty

We observe $o_0,\ldots,o_T$ but not the true $z_0,\ldots,z_T$. If the hidden states were known, we could estimate $K_{ij}$ by frequency counts. Baum-Welch uses **expected, fractional counts** instead.

## Step 1: Initialize

Begin with guesses such as $p_m^{(0)}=0.7$ and $p_o^{(0)}=0.6$, defining an initial model $\psi^{(0)}$.

## Step 2: E-step

Estimate posterior probabilities, conditioned on the *whole* observation sequence:

$$\gamma_t(i)=P(z_t=i\mid o_{0:T},\psi),$$

$$\xi_t(i,j)=P(z_t=i,z_{t+1}=j\mid o_{0:T},\psi).$$

These represent expected hidden-state counts and expected transition counts.

## Step 3: M-step

For a general, unconstrained HMM transition matrix:

$$\boxed{K_{ij}^{\mathrm{new}}=\frac{\sum_{t=0}^{T-1}\xi_t(i,j)}{\sum_{t=0}^{T-1}\gamma_t(i)}.}$$

In the Tag environment, it is preferable to fit the *structured* model parameters $p_m$ and $p_o$, rather than all $400^2$ entries separately. A mode-persistence estimate is

$$p_m^{\mathrm{new}}=\frac{\sum_{t=0}^{T-1}\sum_m P(m_t=m,m_{t+1}=m\mid o_{0:T})}{T}.$$

Learning $p_o$ is subtler: observed displacement does not always identify the movement command, especially at boundaries. Fit the structured likelihood or augment the latent model with movement-command variables.

## Step 4: Repeat

Alternate E-step and M-step until the observed-data log-likelihood $\log P(o_{0:T}\mid\psi)$ improves very little. Baum-Welch may converge to a local optimum, not necessarily the global optimum.

# 7. Forward-backward algorithm for the E-step

Unlike online filtering, offline HMM training can use *future observations* to infer earlier hidden states.

## Forward probabilities

Define $\alpha_t(z)=P(o_{0:t},z_t=z)$. Then

$$\alpha_0(z)=\mu(z)O(o_0\mid z),$$

$$\boxed{\alpha_{t+1}(z')=O(o_{t+1}\mid z')\sum_zK(z'\mid z)\alpha_t(z).}$$

Condition the observation likelihood on the known robot position in the Tag implementation.

## Backward probabilities

Define $\beta_t(z)=P(o_{t+1:T}\mid z_t=z)$. Then

$$\beta_T(z)=1,$$

$$\boxed{\beta_t(z)=\sum_{z'}K(z'\mid z)O(o_{t+1}\mid z')\beta_{t+1}(z').}$$

## Smoothing and pair probabilities

Combine both passes:

$$\boxed{\gamma_t(z)=\frac{\alpha_t(z)\beta_t(z)}{\sum_j\alpha_t(j)\beta_t(j)}.}$$

$$\boxed{\xi_t(z,z')=\frac{\alpha_t(z)K(z'\mid z)O(o_{t+1}\mid z')\beta_{t+1}(z')}{P(o_{0:T})}.}$$

Use scaled recursions or log-space calculations to avoid underflow for long sequences.

| Method | Conditioning information | Purpose |
|:--|:--|:--|
| Filtering | Observations through time $t$ | Online state estimation |
| Smoothing | Full trajectory through $T$ | Offline training/inference |
| Viterbi | Full trajectory through $T$ | One most likely hidden-state path |

# 8. Tag-game implementation: one RL timestep

The robot's position $x_t$ is observable; the opponent's hidden state is $z_t=(y_t,m_t)$. Maintain a $400$-entry belief vector $b_t$.

1. **Initialize:** start with $b^-_0(y,m)=1/400$, then condition on the initial observation $o_0$.
2. **Act:** the DQN chooses $a_t\in\{U,D,L,R\}$ and the environment returns $o_{t+1},r_t,$ and termination flags.
3. **Predict:** using a row-source/column-destination convention, $b^-_{t+1}=K^Tb_t$.
4. **Correct:** construct $\ell_{t+1}(z)=O(o_{t+1}\mid z,x_{t+1})$ and update

   $$\boxed{b_{t+1}=\frac{\ell_{t+1}\odot b^-_{t+1}}{\sum_z\ell_{t+1}(z)b^-_{t+1}(z)}.}$$

5. **Learn control:** feed $u_t=[x_t,b_t]$ to a DQN estimating $Q_\theta(u_t,a)$. For a nonterminal transition, the TD target is

   $$y_t^{\mathrm{TD}}=r_t+\gamma\max_{a'}Q_{\theta^-}(u_{t+1},a'),$$

   and the critic/control loss is

   $$\boxed{L_{\mathrm{DQN}}(\theta)=\left(Q_\theta(u_t,a_t)-y_t^{\mathrm{TD}}\right)^2.}$$

The HMM updates **beliefs** through Bayesian inference; the DQN updates **network weights** through TD regression. DQN does *not* directly train the HMM transition probabilities in this two-stage design.

## Architecture

```text
Tag environment (observation, reward)
             |
             v
HMM: predict hidden-state belief
             |
             v
HMM: observation correction
             |
             v
Robot position + 400-dim belief
             |
             v
DQN network: Q(u, Up/Down/Left/Right)
             |
             v
Select action; execute; repeat
```

# 9. End-to-end training plan

**Phase 1: Train the HMM offline.** Collect masked-observation trajectories, initialize model parameters, perform forward-backward E-steps and structured M-steps, and freeze the trained model.

**Phase 2: Train HMM + DQN.** At each environment step update the belief with the frozen HMM, use $[x_t,b_t]$ as the DQN input, store $(u_t,a_t,r_t,u_{t+1},\mathrm{done})$ in replay, and train from TD targets.

```python
# Conceptual pseudocode; adapt interfaces to your environment.
dataset = collect_masked_observation_trajectories(env)
hmm = HMM(num_positions=100, num_modes=4)
hmm.initialize_parameters()
for _ in range(num_em_iterations):
    counts = forward_backward(dataset, hmm)  # E-step
    hmm.update_parameters(counts)            # M-step
hmm.freeze()

dqn = DQN(input_dim=402, num_actions=4)
for episode in range(num_episodes):
    obs, info = env.reset()
    belief = hmm.initial_belief(obs)
    while True:
        u = concat(obs['robot_position'], belief)
        a = dqn.select_action(u)
        next_obs, reward, terminated, truncated, info = env.step(a)
        next_belief = hmm.correct(hmm.predict(belief), next_obs)
        u_next = concat(next_obs['robot_position'], next_belief)
        dqn.store_transition(u, a, reward, u_next, terminated)
        dqn.train_step()
        obs, belief = next_obs, next_belief
        if terminated or truncated:
            break
```

For time-limit truncation, handle bootstrapping differently from true termination according to the desired episode/continuing-task convention.

# 10. Experiment B: unknown visibility radius

In Experiment A, the visibility rule is known. In Experiment B, the visibility threshold $\epsilon_t$ changes and is *not* observed by the robot:

$$d(x_t,y_t)\le\epsilon_t.$$

Do **not** pass the simulator's true $\epsilon_t$ to the HMM. A principled extension is to introduce a discrete hidden radius regime:

$$\boxed{z_t=(y_t,m_t,\epsilon_t).}$$

With $K_\epsilon$ radius regimes, the hidden-state count becomes $400K_\epsilon$; five regimes produce 2,000 states. Define or learn $P(\epsilon_{t+1}\mid\epsilon_t)$.

A simpler approximation is to marginalize over a prior radius distribution:

$$O(o_t\mid y_t,m_t,x_t)=\sum_\epsilon P(\epsilon)O(o_t\mid y_t,m_t,x_t,\epsilon).$$

This simple marginalization loses temporal correlations unless they are modeled separately.

# 11. Suggested implementation milestones

1. **Exact-model filter:** Implement and validate the 400-state belief updates with known $p_o,p_m$. Verify transition probabilities, belief normalization, and observation masking.
2. **Learned HMM:** Fit the structured model from partial observations with Baum-Welch. Compare learned $p_o,p_m$ to known simulator values *for evaluation only*.
3. **HMM-DQN:** Feed the belief into DQN, train using TD learning, and benchmark against PPO, DRQN, and DynaMITE-RL. Start with Experiment A; extend to B afterward.

## Five equations to remember

$$\boxed{K(z'\mid z)=P(z_{t+1}=z'\mid z_t=z)}$$

$$\boxed{b^-_{t+1}(z')=\sum_zK(z'\mid z)b_t(z)}$$

$$\boxed{b_{t+1}(z')\propto O(o_{t+1}\mid z')b^-_{t+1}(z')}$$

$$\boxed{K_{ij}^{\mathrm{new}}=\frac{\sum_t\xi_t(i,j)}{\sum_t\gamma_t(i)}}$$

$$\boxed{L_{\mathrm{DQN}}=(Q_\theta(u_t,a_t)-y_t^{\mathrm{TD}})^2}$$

**Takeaway:** The HMM estimates the hidden world state; DQN learns the robot's decisions. This separation offers an interpretable alternative to an RNN-based value learner such as DRQN.
