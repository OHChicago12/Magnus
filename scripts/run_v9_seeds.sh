#!/bin/bash
for s in 1 2 3; do
  for run in memory8 control; do
    PYTHONPATH=. caffeinate -dims python scripts/train_memory_experiment_v8.py --run $run --seed $s --perturb --hide alpha beta vc --tag _v9strict_s$s
  done
done