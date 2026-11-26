#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python}; LOG=outputs/queue4.log; say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
for seed in 0 1 2; do
  for a in 1 2; do
    say "augh seed $seed attempt $a"
    PYTHONUNBUFFERED=1 $PY scripts/finetune_v2.py --seed $seed --aug-heldout > outputs/v2_augh_s$seed.log 2>&1
    if grep -q "total minutes" outputs/v2_augh_s$seed.log; then say "augh seed $seed done: $(grep 'test AUROC' outputs/v2_augh_s$seed.log)"; sleep 20; break; fi
    say "augh seed $seed failed"; sleep 60
  done
done
OPENBLAS_NUM_THREADS=2 python scripts/analyze_v2.py 2>&1 | grep -v Warn > outputs/analysis_v2_stdout.txt
say "QUEUE4 FINISHED"
