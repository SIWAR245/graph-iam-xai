# Code snapshots of earlier experiments

The project root holds the final code (Experiment 3 and the held-out
evaluation). These folders keep the exact code of the two earlier experiments
so that their numbers stay reproducible.

| Folder | Experiment | What it is |
|---|---|---|
| `experiment_1/` | Experiment 1 (original thesis code) | Unchanged original code (`ORIGINAL_README.md`). Results: `artifacts/experiment_1/`. |
| `experiment_2/` | Experiment 2 (shortcuts removed, diagnostic) | Code that produced `artifacts/experiment_2/` and `data_experiment_2/`. |

Run each snapshot from inside its own folder (the generator only writes inside
the current folder), then move the outputs to the project root if you want the
notebooks to read them:

```powershell
cd experiments_code/experiment_2
python generator.py --out data --accounts 5600 --data-seed 7 --split-seed 10010 --reset
python experiments.py --data data --out artifacts/experiment_2 --configs gat_L5 rgcn_L5 gcn_L5 --seeds 7 17 29 --skip-audit
```

```powershell
cd experiments_code/experiment_1
python pipeline.py --root . --accounts 5600 --epochs 120 --layers 5
```

Experiment 1 was run with torch 2.14.0 and torch-geometric 2.8.0.post1; the
root `requirements.txt` (torch 2.14.1, torch-geometric 2.8.1) reproduces the same
Experiment 1 probabilities.
