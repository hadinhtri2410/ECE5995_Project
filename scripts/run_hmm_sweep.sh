#!/usr/bin/env bash
# Train HMM-DQN on every sweep setting x 3 seeds, JOBS at a time. Each job waits until its
# setting's Baum-Welch fit (results/hmm_sweep/fit_<setting>.json) exists, so it can run
# alongside `hmm_dqn.py fit`.
#   bash scripts/run_hmm_sweep.sh            # JOBS=8 SEEDS="0 1 2" by default
#   ONLY="pm0.9_po0.3 pm0.9_po0.5" bash scripts/run_hmm_sweep.sh   # just these settings
set -u
cd "$(dirname "$0")/.."
JOBS=${JOBS:-8}
SEEDS=${SEEDS:-"0 1 2"}
ONLY=${ONLY:-}
OUT=results/hmm_sweep
mkdir -p $OUT/logs
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2

# settings whose fit already exists go first, so waiting jobs do not hold slots
settings=$(ONLY="$ONLY" python -c "import os, sys; sys.path.insert(0, 'scripts'); from hmm_dqn import SETTINGS, OUT
names = os.environ['ONLY'].split() or list(SETTINGS)
print(' '.join(sorted(names, key=lambda s: not os.path.exists(os.path.join(OUT, f'fit_{s}.json')))))")
for s in $settings; do for seed in $SEEDS; do echo "$s $seed"; done; done |
  xargs -P "$JOBS" -L 1 sh -c '
    s=$0; seed=$1
    [ -f '"$OUT"'/${s}_s${seed}_eval.json ] && exit 0
    while [ ! -f '"$OUT"'/fit_${s}.json ]; do sleep 20; done
    python scripts/hmm_dqn.py train --setting $s --seed $seed --cpu > '"$OUT"'/logs/train_${s}_s${seed}.log 2>&1 \
      || echo "FAILED $s $seed"'
echo "all training jobs finished"
