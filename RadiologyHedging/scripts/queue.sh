#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python}; LOG=outputs/queue.log; say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
for seed in 1 2 0; do
  for a in 1 2; do
    say "seed $seed attempt $a"
    $PY scripts/finetune_reports.py --seed $seed > outputs/finetune_s$seed.log 2>&1
    if grep -q "total minutes" outputs/finetune_s$seed.log; then say "seed $seed done: $(grep 'test AUROC' outputs/finetune_s$seed.log)"; sleep 20; break; fi
    say "seed $seed failed"; sleep 60
  done
done
say "QUEUE FINISHED"
