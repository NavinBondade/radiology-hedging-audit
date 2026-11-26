#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
PY=${PYTHON:-python}; LOG=outputs/queue2.log; say() { echo "[$(date '+%H:%M:%S')] $*" | tee -a "$LOG"; }
for job in "aug 0" "base 0" "aug 1" "base 1" "aug 2" "base 2"; do
  set -- $job; tag=$1; seed=$2; flag=""; [ "$tag" = aug ] && flag="--aug"
  for a in 1 2; do
    say "$tag seed $seed attempt $a"
    $PY scripts/finetune_v2.py --seed $seed $flag > outputs/v2_${tag}_s$seed.log 2>&1
    if grep -q "total minutes" outputs/v2_${tag}_s$seed.log; then say "$tag seed $seed done: $(grep 'test AUROC' outputs/v2_${tag}_s$seed.log)"; sleep 20; break; fi
    say "$tag seed $seed failed"; sleep 60
  done
done
say "QUEUE2 FINISHED"
