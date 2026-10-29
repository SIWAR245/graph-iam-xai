#!/bin/sh
# Exact commands used for Experiment 3 (two parallel lanes). Run from the project root: sh scripts/run_experiment_3_a.sh
mkdir -p artifacts/experiment_3/logs
python -W ignore generator.py --out data_experiment_3 --accounts 5600 --data-seed 7 --split-seed 10010 --reset > artifacts/experiment_3/logs/gen.log 2>&1
python -W ignore audit.py --data data_experiment_3 > artifacts/experiment_3/logs/audit.json 2>&1 && touch artifacts/experiment_3/logs/AUDIT_OK
python -W ignore baselines.py --data data_experiment_3 --out artifacts/experiment_3/baselines.json > artifacts/experiment_3/logs/baselines.log 2>&1
python -W ignore experiments.py --data data_experiment_3 --out artifacts/experiment_3 --configs gat_L5 --seeds 7 17 29 --skip-audit --threads 1 > artifacts/experiment_3/logs/lane_a.txt 2>&1
