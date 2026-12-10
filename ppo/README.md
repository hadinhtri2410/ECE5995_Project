# PPO on the time-varying tag POMDP

Meshal's part of the method comparison: the original **PPO** (Schulman et al., 2017),
benchmarked on the shared `ModeTag` envs. The study then keeps the algorithm fixed and asks
what the agent needs to see to play well. It does this through three input variants: frame
stacking, an external memory, and a direction-to-opponent feature.

- [Experiment design](#experiment-design)
- [How to run](#how-to-run)
- [What gets written where](#what-gets-written-where)
- [Results](#results)
- [References](#references)

## Experiment design

### The learner (`agent.py`)

This is plain PPO as published:
- **Network:** a feedforward actor-critic with separate 2 × 64 tanh networks for the policy
  and the value.
- **Objective:** clipped, with ε = 0.2.
- **Advantages:** GAE with λ = 0.95 and γ = 0.95. γ matches the project's
  discounted-return metric.

Training and update settings:
- 8 parallel envs × 128 steps per update.
- 4 epochs × 4 minibatches.
- Learning rate 2.5e-4, annealed to 0.
- Entropy coefficient 0.01; value coefficient 0.5; gradient clipping at 0.5.
- 2M environment steps; 3 training seeds per variant.

When an episode hits the 100-step limit, the value is bootstrapped instead of being treated
as a terminal state.

These settings are never changed between variants. Every number below differs only in
**what the agent sees and remembers**.

### Environments

| Env id | What varies over time | Notes |
|---|---|---|
| `ModeTag-A-v0` | the opponent's hidden mode (dynamics) | visible in the same row or column |
| `ModeTag-Bspline-v0` | the visibility radius ε(t) | **the B used for PPO**. Defined in `ppo/envs.py`. |
| `ModeTag-B-v0` | ε(t) = 3 + 2 sin(2πt/50) | the original placeholder; first runs only |
| `ModeTag-Spread-v0` | ε(t) = 4 + w·S(t), w = `eps_spread` | the team's "varying observation" grid (see below) |

About `ModeTag-Bspline-v0`:
- It is B with the sine radius replaced by a random smooth curve, `BSplineSchedule(1, 5, 24, 100)`,
  drawn fresh each episode.
- With the sine, the radius is the same every episode, so knowing t gives it away. Here it
  doesn't. The time-step variant shows this: `+ time` helped on the sine B and does nothing
  on B-spline.
- It is registered in `ppo/envs.py`, not `tag_env/presets.py`, so the shared package is
  unchanged until the team adopts it.

### Input variants (all optional, combinable)

The base input is the env's own vector encoding: one-hot of the robot's cell (100), and
one-hot of the opponent's cell or "hidden" (101).

| Flag | What the network gets in addition | Variant name |
|---|---|---|
| *(none)* | nothing: **original PPO** | `k1` |
| `--time` | t / 100 | `_t` |
| `--frames k` | the last k observations, oldest first, zero-padded at the start | `k4` |
| `--memory k --write auto` | k slots holding past observations; a fixed rule writes every sighting | `m2_auto` |
| `--memory k --write learned` | the same slots, but the agent decides when to write, through an extra write bit (8 joint actions) | `m2_learned` |
| `--memory k --write always` | writes every turn: the same as frame stacking, inside the memory code | `m2_always` |
| `--age` | for each memory slot, turns since it was written, divided by 100 | `_age` |
| `--rel sign` | [seen, sign dx, sign dy] to the opponent and to each remembered sighting | `_sign` |
| `--rel offset` (or bare `--rel`) | [seen, dx/9, dy/9] | `_rel` |
| `--rel dist` | [seen, (\|dx\| + \|dy\|)/18] | `_dist` |

How the memory works (`memory.py`):
- It follows the external-memory design of Toro Icarte et al. (2020) and Peshkin et al.
  (1999).
- A write shifts the current observation into slot 1, and the oldest slot falls out.
- Nothing changes without a write, so a sighting can stay for the whole episode.
- There is no write cost. Overwriting is the cost, because writing pushes old memories out.

How the direction features work (`--rel`):
- They are zero whenever the position is unknown: the opponent is hidden, or a slot is empty.
- For memory slots they are measured from the robot's *current* cell to the remembered
  sighting.
- For stacked frames each frame keeps its own, measured from where the robot was at that time.

The memory and the direction features change the agent's **input** (and, for the learned
write, its action space). They do not change the learning algorithm, so they are input
ablations of PPO, not new methods. The direction features are hand-designed geometry, the same
knowledge the chase heuristic uses. Keep that in mind when comparing them to the baselines.

### Seeds and evaluation protocol

| Seeds | Used for |
|---|---|
| `1,000,000 + run_seed × 10,000,000 …` | training episodes, a separate block per training seed |
| `VAL_SEEDS` 200000–200999 | validation during training (learning curves only), first 200 |
| `EVAL_SEEDS` 100000–100999 | **final benchmark only**, first 500, shared with every method |

The three seed sets never overlap; `wrappers.py` asserts this.

How the benchmark is run:
- Each run is scored with its **final** checkpoint. Checkpoints are never picked using the
  evaluation episodes.
- Scoring uses the project's `tag_env.evaluate`.
- Results are reported with sampled actions, the main result. Greedy (argmax) actions are
  saved too.
- A seed fixes the start positions, the mode sequence and the radius curve, so every method
  sees identical episodes.
- Training and evaluation build the network input with the same `Featurizer`, and tests check
  that they agree step by step.

## How to run

Run everything from the repo root.

```bash
pip install -e ".[ppo,test]"     # torch + matplotlib (+ pytest); or install torch yourself
pytest -q tests/test_ppo.py
```

### Train

```bash
python -m ppo.train --env ModeTag-A-v0 --seed 0                     # original PPO
python -m ppo.train --env ModeTag-Bspline-v0 --frames 4 --seed 1     # 4 stacked frames
python -m ppo.train --env ModeTag-A-v0 --memory 2 --write auto --age --rel sign   # best variant
python -m ppo.train --env ModeTag-A-v0 --memory 2 --write learned --age           # learned write
python -m ppo.train --env ModeTag-A-v0 --set p_o=0.6 --total-steps 500000         # change env / PPO settings
```

- `python -m ppo.train -h` lists every option. Each PPO setting is a flag, e.g.
  `--lr`, `--ent-coef` or `--total-steps`.
- A 2M-step run takes about 7–8 minutes on one CPU core.
- Runs are independent, so run them in parallel.

To reproduce the main table (2 envs × 9 variants × 3 seeds = 54 runs):

```bash
for env in ModeTag-A-v0 ModeTag-Bspline-v0; do for s in 0 1 2; do
  for v in "" "--frames 4" "--memory 2 --write auto --age" \
           "--rel dist" "--rel sign" "--rel offset" "--frames 4 --rel offset" \
           "--memory 2 --write auto --age --rel sign" "--memory 2 --write auto --age --rel offset"; do
    echo "--env $env --seed $s${v:+ $v}"     # no trailing space: xargs -L would join lines
  done; done; done | xargs -P 8 -L 1 python -m ppo.train    # 8 runs at a time
```

Add `"--time"`, `"--memory 2 --write learned --age"`, `"--memory 4 ..."` and so on for the
other rows in `results/ppo/all_results.tsv`.

### Benchmark, baselines, table, plots

```bash
# PPO checkpoints on the 500 evaluation episodes (sampled and greedy)
python -m ppo.evaluate_ppo "runs/*/model.pt" --episodes 500 --action both --out-dir results/ppo

# random / chase / QMDP on the B-spline env (A and B already have CSVs in results/)
python -m ppo.eval_baselines --env ModeTag-Bspline-v0 --episodes 500

# every variant and baseline in one tab-separated table (pastes into a spreadsheet)
python -m ppo.table

# learning curves for chosen variants, with baselines as dashed lines
python -m ppo.plot runs --envs ModeTag-A-v0 ModeTag-Bspline-v0 \
    --variants k1 k1_dist k1_sign k1_rel m2_auto_age m2_auto_age_dist m2_auto_age_sign m2_auto_age_rel \
    --out results/ppo/minimise/ladder.png
```

Quote the glob: the script expands it, which also works on Windows. A checkpoint carries its
env id, env settings and input settings, so `evaluate_ppo` needs nothing else.

### The team's experiment grid

This is the grid the teammates ran (MAMBA_Dreamer, HMM-DQN). Every setting not listed is the
A default: p_m 0.9, p_o 0.8, row/column visibility. The protocol is 3 seeds per setting and
1000 evaluation episodes.

| Group | Settings | How |
|---|---|---|
| Varying p_m | 0.3, 0.5, 0.7, 0.9 | `--env ModeTag-A-v0 --set p_m=0.3` |
| Varying p_o | 0.3, 0.5, 0.7, 0.9 (Tri also 0.4, 0.6) | `--env ModeTag-A-v0 --set p_o=0.3` |
| Varying observation | w = 0.01, 1, 2, 3, 4 (Tri also 0) | `--env ModeTag-Spread-v0 --set eps_spread=2` |
| Flee | flee_p = 0.6 | `--env ModeTag-Flee-v0 --set flee_p=0.6` |

How `ModeTag-Flee-v0` works:
- It is A with Tri's fleeing opponent. With probability `flee_p` the opponent takes the move
  that gets it furthest from the robot; otherwise it moves as usual.
- The opponent code is not copied. `ppo/envs.py` loads `Flee` and `ReactiveModeTagEnv` from
  Tri's `scripts/opponent_difficulty.py`, which is unchanged, so all methods share one copy.
- That script came to `main` after this branch was created. This branch has an identical copy,
  so merging `main` doesn't conflict.
- As a check: chase captures 63.7% against flee_p = 0.6 (1000 episodes), against 99% on plain A.

Flee results, all methods (flee_p = 0.6, 1000 evaluation episodes, undiscounted return):

| Method | Capture % | Mean length | Return |
|---|---|---|---|
| Random | 2.7 | 98.0 | −97.7 |
| Chase | 63.7 | 62.2 | −55.2 |
| PPO (k1) | 5.3 | 97.0 | −96.4 |
| PPO-mod (`m2_auto_age_sign`) | 91.9 | 36.6 | −26.4 |
| Double DRQN (Dhiro) | 5.5 | 95.3 | −94.7 |
| MAMBA (I-Chia) | 57.0 | 72.5 | −66.2 |
| HMM-DQN (Tri, mode-walk) | 90.7 | 44.4 | −34.5 |

- The teammates' rows are copied from their sheets, not produced by this code.
- The DRQN row is Dhiro's updated run (it replaces an earlier 98.4%). Like the original PPO, it
  never learns to catch the fleeing opponent.
- Only PPO-mod and HMM-DQN beat chase here.
- The HMM-DQN row is Tri's mode-walk run, which is starred in the report's table.

How `ModeTag-Spread-v0` sets the radius:
- The radius is 4 + w·S(t), where S(t) is a random B-spline between −1 and 1, drawn fresh
  each episode. w = 0 gives a constant radius of 4.
- **Assumption, to confirm with the team:** that S(t) is a B-spline at all, and its 24
  control points.
- What we do know matches: w = 0.01 and w = 1 give the same game, as Tri's notes say.

How changed settings are named:
- A run with `--set` gets the settings in its name, e.g. `runs/ModeTag-A-v0_pm0.3_k1_s0`. So
  runs with different settings never overwrite each other.
- Every later file follows the same name: the CSVs, the tables and the plot columns.

```bash
# train: 14 settings x 3 seeds = 42 runs per variant; --val-every 10 = a validation every ~10k steps,
# the resolution of env_steps_to_converge (adds ~2-3 min per run)
for s in 0 1 2; do
  for set in "p_m=0.3" "p_m=0.5" "p_m=0.7" "p_m=0.9" "p_o=0.3" "p_o=0.5" "p_o=0.7" "p_o=0.9"; do
    echo "--env ModeTag-A-v0 --set $set --seed $s --val-every 10"; done
  for w in 0.01 1 2 3 4; do
    echo "--env ModeTag-Spread-v0 --set eps_spread=$w --seed $s --val-every 10"; done
  echo "--env ModeTag-Flee-v0 --set flee_p=0.6 --seed $s --val-every 10"
done | xargs -P 8 -L 1 python -m ppo.train            # e.g. ppo.train --memory 2 --write auto --age --rel sign

# evaluate on all 1000 evaluation episodes, then the table in the teammates' columns
python -m ppo.evaluate_ppo "runs/*_p[mo]*/model.pt" "runs/ModeTag-Spread-v0_*/model.pt" \
    "runs/ModeTag-Flee-v0_*/model.pt" --episodes 1000 --action sample --out-dir results/ppo/team
python -m ppo.table --format sheet                      # -> results/ppo/team/team_<variant>.tsv

# optional: baselines on the same settings
python -m ppo.eval_baselines --env ModeTag-A-v0 --set p_m=0.3 --episodes 1000

# optional: how the trained policies track the opponent (edge cells, staying in view)
python -m ppo.analyse_tracking --out results/ppo/tracking_k1.csv
```

`p_m=0.9` and `p_o=0.8` are the defaults, but passing them explicitly gives the run its own
name. That keeps it apart from the earlier A runs, which were evaluated on 500 episodes.

Use a trained policy from Python:

```python
from ppo.policy import PPOPolicy
from tag_env import evaluate, EVAL_SEEDS
policy = PPOPolicy.load("runs/ModeTag-A-v0_m2_auto_age_sign_s0/model.pt")  # greedy=True for argmax
records, summary = evaluate(policy, policy.env_id, EVAL_SEEDS[:500], env_kwargs=policy.env_kwargs)
```

## What gets written where

### Training: `runs/<env>_<variant>_s<seed>/`

This folder is gitignored. The checkpoints are not in the repo; retrain them with the commands
above.

| File | Contents |
|---|---|
| `config.json` | env id, env settings, input settings, seed, every PPO setting: enough to rerun |
| `progress.csv` | one row per PPO update (see below) |
| `model.pt` | final weights plus everything `PPOPolicy.load` needs |

The `progress.csv` columns:
- **Bookkeeping:** `update`, `global_step`, `time_s`, `lr`.
- **Training episodes finished in that update:** `train_episodes`, `train_return`,
  `train_discounted_return`, `train_capture_rate`, `train_length`.
- **PPO diagnostics:** `policy_loss`, `value_loss`, `entropy`, `approx_kl`, `clipfrac`,
  `explained_variance`.
- **Memory runs only:** `write_rate`, `write_given_visible`, `write_given_hidden`.
- **Validation:** `val_discounted_return`, `val_discounted_return_se`, `val_capture_rate`,
  `val_length`. These are filled every 50 updates, plus the first and last update.

Console output goes to stdout. The batch runs here were logged to `runs/logs/<run>.log`.

### Benchmark: `results/ppo/`

| File | Contents |
|---|---|
| `<run>_sample.csv`, `<run>_greedy.csv` | one row per evaluation episode, in the same columns as the baseline CSVs: `seed, return, discounted_return, length, tagged, truncated, visible_fraction, …` |
| `summary.csv` | one row per (env, variant, action) **in that `evaluate_ppo` call**: mean over the 3 training seeds and sd across seeds of return and capture rate, plus length, capture time, visible fraction and write rates |
| `all_results.tsv` | `ppo.table` output: every baseline and PPO variant found under `results/`, including the search columns below, undiscounted return and capture SD |
| `team/team_<variant>.tsv` | `ppo.table --format sheet`: the team grid laid out like the teammates' sheets (title row, groups, notes), in their columns (`capture_rate_pct`, `mean_length`, `mean_return` (undiscounted), `capture_sd (seeds)`, `mean_discounted_return`), plus `env_steps_to_converge`: environment steps until validation capture first reaches 95% of its final value |
| `tracking_k1.csv` | `ppo.analyse_tracking`: per p_m / p_o setting, how often the opponent is on an edge cell, still visible on the next step, comes back into view, and how many captures follow a visible step (original PPO, 300 episodes per seed) |
| `*.png` | learning curves from `ppo.plot`: validation return and capture rate against steps, mean ± sd over seeds |

The results are split by batch:
- `results/ppo/`: plain, time and stacking runs on A, sine B and B-spline, plus the memory runs.
- `results/ppo/rel/`: offset features.
- `results/ppo/minimise/`: sign, distance and 4 frames + offset.

Each folder has its own `summary.csv`. `all_results.tsv` combines them all.

Extra columns in `all_results.tsv`:
- `Steps opponent hidden`: average turns per episode with the opponent out of view.
- `Never seen (%)`: episodes in which the opponent was never visible at all.

These two columns show *where* a policy gains: pursuit while the opponent is visible, or
search while it is hidden.

The baseline CSVs are `results/<random|chase|qmdp>_<env>.csv`, one row per evaluation episode.

## Results

These are the main rows: 500 evaluation episodes, sampled actions, mean of 3 training seeds.
Each cell is discounted return / capture rate. The full set is in `results/ppo/all_results.tsv`.

| Method | A | B (B-spline) |
|---|---|---|
| Random | −16.98 / 39.4% | −16.80 / 37.8% |
| **PPO, original (`k1`)** | **−10.19 / 90.2%** | **−13.15 / 68.5%** |
| PPO + 4 frames | −10.63 / 90.3% | −12.78 / 74.9% |
| PPO + 2-slot memory (auto write) + age | −9.47 / 93.0% | −12.48 / 72.4% |
| PPO + direction (sign) | −5.25 / 99.9% | −6.08 / 99.3% |
| PPO + direction (sign) + 2-slot memory | −3.60 / 99.6% | −5.85 / 99.2% |
| Chase last seen | −5.88 / 99.0% | −9.50 / 86.4% |
| QMDP (knows the model) | −3.70 / 99.8% | −7.83 / 86.8% |

**Original PPO learns but stays well below chase.** Stacking frames or adding memory barely
helps. In B, plain PPO never sees the opponent in 17.6% of episodes.

**The bottleneck is how the input is encoded.** With one-hot cells, the network must learn a
separate rule for every (robot, opponent) pair of cells. Adding the direction to the opponent
closes the gap. A minimisation ladder shows which part of that direction matters:

| Extra input | A, no memory | A, memory | B, no memory | B, memory |
|---|---|---|---|---|
| none | −10.19 | −9.47 | −13.15 | −12.48 |
| distance: [seen, d] | −10.42 | −9.21 | −13.00 | −12.59 |
| sign: [seen, ±1, ±1] | −5.25 | **−3.60** | −6.08 | **−5.85** |
| offset: [seen, dx, dy] | −6.55 | −4.27 | −7.04 | −6.78 |

Distance alone does nothing. Sign beats the full offset and learns about 5× faster, probably
because it gives the network the sharp left/right cut directly.

**What PPO actually learns once it has the direction is search.**
- PPO + sign without memory sees *less* than chase, which remembers the last sighting, yet it
  beats chase.
- When the opponent is visible, both do the same thing: step toward it.
- The difference is what happens when it's hidden. Chase walks to the last sighting, then moves
  at random.
- In B, chase and QMDP never see the opponent in about 13% of episodes. PPO + sign misses it in
  1.3%.
- So "PPO beats chase" here means PPO learned a better search than a random walk. A heuristic
  with a better search rule would be the fairer comparison, and it has not been run yet.

Other findings:
- **4 stacked frames + offset** is clean on A (−5.15). On B-spline it stalls at −8.81, below a
  single frame with offset (−7.04), on all 3 seeds. A likely cause, untested: each old frame's
  direction is measured from where the robot was then.
- **Learned write vs rule write:** with offsets they score the same on A (−4.32 vs −4.27).
  With offsets the learned write becomes more selective on A. It writes on 90% of turns when
  the opponent is visible and 48% when it is hidden. Without offsets the rates are 80% and 60%.
- **The time step** helps only on the sine B, where the radius is the same every episode.

Not done yet:
- the "both change" setting;
- a chase-plus-search baseline;
- giving teammates' methods the same direction input for a like-for-like comparison.

## References

- J. Schulman, F. Wolski, P. Dhariwal, A. Radford, O. Klimov. *Proximal Policy Optimization
  Algorithms.* 2017. https://arxiv.org/abs/1707.06347
- J. Schulman, P. Moritz, S. Levine, M. Jordan, P. Abbeel. *High-Dimensional Continuous
  Control Using Generalized Advantage Estimation.* ICLR 2016. https://arxiv.org/abs/1506.02438
- R. Toro Icarte, R. Valenzano, T. Q. Klassen, P. Christoffersen, A.-m. Farahmand,
  S. A. McIlraith. *The act of remembering: a study in partially observable reinforcement
  learning.* 2020. https://arxiv.org/abs/2010.01753
- L. Peshkin, N. Meuleau, L. P. Kaelbling. *Learning Policies with External Memory.* ICML
  1999. https://arxiv.org/abs/cs/0103003
- Z. Che, S. Purushotham, K. Cho, D. Sontag, Y. Liu. *Recurrent Neural Networks for
  Multivariate Time Series with Missing Values.* Scientific Reports 8, 2018.
  https://doi.org/10.1038/s41598-018-24271-9. This is the precedent for the memory age
  feature (time since last observation).
