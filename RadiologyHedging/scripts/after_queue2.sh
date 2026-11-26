#!/usr/bin/env bash
cd "$(dirname "$0")/.." || exit 1
until grep -q "QUEUE2 FINISHED" outputs/queue2.log; do sleep 60; done
OPENBLAS_NUM_THREADS=2 python scripts/analyze_v2.py 2>&1 | grep -v Warn > outputs/analysis_v2_stdout.txt
echo "ANALYSIS V2 DONE" >> outputs/queue2.log
