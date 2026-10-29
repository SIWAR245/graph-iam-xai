# Explainable Detection of Misconfigured AWS IAM Policies using Graph-Based XAI

Master's thesis project (ISI, University of Tunis El Manar, 2025–2026).
Author: Siwar Melliti. Supervisor: Mrs. Nihel Ben Youssef.

A graph neural network that **flags risky AWS IAM policies** and **points to the
exact statements behind each risk**. Both the alerts and the explanations are
checked against an auditable semantic oracle, itself verified against the AWS
IAM policy simulator.

## Why

IAM risk is combinatorial: a dangerous configuration often spans several
policies, and each line on its own is harmless (for example, a permission to
assume an admin role in one policy, and a trust policy accepting that caller in
another). Real incident data never says which statements caused a risk, so this
project builds a controlled benchmark with statement-level ground truth.

## Pipeline

```text
Policy Sentry least-privilege seeds
        |  mutation in place + recorded ground truth + benign twins
        v
Semantic oracle (stated IAM subset) -> labels + witness statements
        |  information barrier: oracle outputs are targets, never features
        v
Heterogeneous permission graph (6 node types, 20 relations)
        v
Residual GNN with two heads
   - policy head:   is the designated policy risky?
   - evidence head: which statements carry the risk?
        v
Explanation tests: exact recovery, Fid+, keep-only, oracle necessity
```

## Main results (Experiment 3, GCN, L = 5, 34k parameters)

- Every risk family detected, with no false alarm on any seed.
- Explanations: exact recovery 1.00, Fid+ 0.99, every selected statement necessary according to the oracle.
- Oracle vs AWS `iam:SimulateCustomPolicy`: 278,474 decisions, 0 disagreements.
- Held-out template (written after every choice was frozen): F1 0.77 to 0.92, precision 1.000; misses are silent and traced to gaps in training coverage.

The oracle covers a stated IAM subset (identity policies, role trust policies,
Lambda, and the MFA, SourceIp, PrincipalOrgID and PassedToService conditions).
Resource-based policies, SCPs and permission boundaries are out of scope.
Localisation is verified within this subset; it is not a proof of causation.

## Repository layout

| Path | Content |
|---|---|
| `generator.py`, `mutations.py`, `policy_sentry_adapter.py` | Account generator, recorded mutations, benign twins |
| `semantics.py`, `audit.py` | Semantic oracle and corpus audit |
| `graph.py` | Permission graph construction |
| `model.py`, `train.py` | Dual-head GNN (GCN, R-GCN, GAT), training, max-margin thresholds |
| `explain.py`, `validation.py`, `minimality_check.py`, `posthoc.py` | Explanation selection, counterfactual and necessity tests, post-hoc baselines |
| `baselines.py` | Non-graph baselines (DeepSets, logistic regression, local rules) |
| `experiments.py`, `summarize.py`, `make_results.py` | Experiment runner and result tables |
| `generate_holdout.py`, `evaluate_holdout.py`, `diagnose_holdout.py` | Held-out template and its diagnosis |
| `compare_with_aws.py` | Oracle vs AWS IAM policy simulator comparison |
| `app.py`, `demo.py` | Interactive Streamlit prototype |
| `notebooks/` | Notebooks per experiment |
| `experiments_code/` | Exact code snapshots of Experiments 1 and 2 |
| `scripts/` | Exact commands used for Experiment 3 |
| `tests/` | Test suite |

Generated data (`data_*/`) and trained models (`artifacts/`) are not versioned;
regenerate them with the commands below.

## Setup

Python 3.13.

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Reproduce Experiment 3

```bash
sh scripts/run_experiment_3_a.sh
sh scripts/run_experiment_3_b.sh
python generate_holdout.py --out data_experiment_3_holdout
python evaluate_holdout.py
```

Or step by step:

```bash
python generator.py --out data_experiment_3 --accounts 5600 --data-seed 7 --split-seed 10010 --reset
python audit.py --data data_experiment_3
python experiments.py --data data_experiment_3 --out artifacts/experiment_3 --configs gcn_L5 --seeds 7 17 29 --skip-audit
```

Oracle vs AWS check (requires AWS credentials configured locally; never commit them):

```bash
python compare_with_aws.py --dry-run   # no AWS call
python compare_with_aws.py --profile <your-profile>
```

## Interactive prototype

```bash
python -m streamlit run app.py
```

Runs locally and offline, trains nothing, and shows the model verdict beside
the oracle verdict, the evidence ranking, the oracle's chain of proof, a graph
view, and what-if tests. It needs the Experiment 3 data and models above.

## Tests

```bash
pytest
```
