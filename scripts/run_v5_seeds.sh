#!/bin/bash
mkdir -p logs/training logs/eval
[ -f memexp_results.json ] && cp memexp_results.json logs/eval/memexp_results_backup.json
for s in 1 2 3; do
  for run in control memory8; do
    PYTHONPATH=. python scripts/train_memory_experiment.py --run $run --seed $s --perturb --tag _v5rob_s$s 2>&1 | tee logs/training/v5rob_${run}_s${s}.txt
    mv memexp_results.json logs/eval/memexp_${run}_s${s}.json
  done
done