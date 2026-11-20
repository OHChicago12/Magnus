#!/bin/bash
mkdir -p logs/training logs/eval
for s in 1 2 3; do
  for run in control memory8; do
    PYTHONPATH=. python scripts/train_memory_experiment.py --run $run --seed $s --perturb --tag _v7rob_s$s 2>&1 | tee logs/training/v7rob_${run}_s${s}.txt
    mv memexp_results.json logs/eval/memexp_v7_${run}_s${s}.json
  done
done