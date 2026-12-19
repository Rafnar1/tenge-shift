#!/usr/bin/env bash
# Exact commands that produce every reported number, in order.
# Usage: bash run_all.sh            (real data, configs/default.yaml)
#        CONFIG=configs/smoke.yaml bash run_all.sh   (pipeline check on fake data)
set -euo pipefail
CONFIG=${CONFIG:-configs/default.yaml}
SEEDS=$(python -c "import yaml;print(' '.join(map(str,yaml.safe_load(open('$CONFIG'))['seeds'])))")
ARCH_S=$(python -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['models']['scratch']['arch'])")
ARCH_F=$(python -c "import yaml;print(yaml.safe_load(open('$CONFIG'))['models']['finetune']['arch'])")
EXTRA=${EXTRA:-}   # e.g. EXTRA="--set train.epochs=2"

# 0) data checks + group-aware split (test set must already be committed)
python -m tools.prepare_data --config "$CONFIG"

# 1) main comparison: both arms x all seeds
for s in $SEEDS; do
  python -m src.train --config "$CONFIG" --model scratch  --seed "$s" ${EXTRA:+--set $EXTRA}
  python -m src.train --config "$CONFIG" --model finetune --seed "$s" ${EXTRA:+--set $EXTRA}
done

RUNS=""
for s in $SEEDS; do RUNS="$RUNS scratch_${ARCH_S}_s$s finetune_${ARCH_F}_s$s"; done

# 2) freeze T and tau on validation
python -m src.calibrate --config "$CONFIG" --runs $RUNS
python -m src.selective --config "$CONFIG" --runs $RUNS

# 3) ONE pass over the phone test set
python -m src.predict_test --config "$CONFIG" --runs $RUNS --final

# 4) reports on val + phone (T and tau are not refitted on phone data)
python -m src.calibrate --config "$CONFIG" --runs $RUNS
python -m src.selective --config "$CONFIG" --runs $RUNS
python -m src.analyze   --config "$CONFIG"
python -m src.failures export --config "$CONFIG" --run "finetune_${ARCH_F}_s0"
echo "Now fill results/errors_finetune_${ARCH_F}_s0.csv -> cause, then:"
echo "  python -m src.failures render --config $CONFIG --run finetune_${ARCH_F}_s0"
