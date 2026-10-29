#!/bin/sh
# Second lane of Experiment 3 (waits for lane a to finish the audit). Run from the project root.
while [ ! -f artifacts/experiment_3/logs/AUDIT_OK ]; do sleep 30; done
python -W ignore experiments.py --data data_experiment_3 --out artifacts/experiment_3 --configs gcn_L5 --seeds 7 17 29 --skip-audit --threads 1 > artifacts/experiment_3/logs/lane_b.txt 2>&1
python -W ignore experiments.py --data data_experiment_3 --out artifacts/experiment_3 --configs deepsets_policy --seeds 7 --skip-audit --threads 1 >> artifacts/experiment_3/logs/lane_b.txt 2>&1
for s in 8 9; do
  python -W ignore generator.py --out data_experiment_3_seed$s --accounts 5600 --data-seed $s --split-seed 1001$s --reset > artifacts/experiment_3/logs/gen_seed$s.log 2>&1
  python -W ignore audit.py --data data_experiment_3_seed$s > artifacts/experiment_3/logs/audit_seed$s.json 2>&1
  python -W ignore experiments.py --data data_experiment_3_seed$s --out artifacts/experiment_3_dataseed$s --configs gcn_L5 --seeds 7 --skip-audit --threads 1 >> artifacts/experiment_3/logs/lane_b.txt 2>&1
done
python -W ignore experiments.py --data data_experiment_3_seed8 --out artifacts/experiment_3_dataseed8 --configs gat_L5 --seeds 7 --skip-audit --threads 1 >> artifacts/experiment_3/logs/lane_b.txt 2>&1
