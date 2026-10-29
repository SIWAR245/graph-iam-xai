# IAM Graph XAI v2

An auditable research prototype for policy-risk detection in a stated AWS IAM
subset. It starts from **Policy Sentry** least-privilege policies, injects
controlled security patterns, and derives labels only with an independent,
testable semantic oracle.

## Core design

```text
Policy Sentry healthy policy
        ↓
controlled risk / hard-negative transformation
        ↓
IAM-subset semantic oracle → label + witness
        ↓
heterogeneous GNN and baseline models
        ↓
separate IID and structural-OOD reports
```

Policy Sentry (pinned to `0.15.2`) generates the valid, least-privilege
identity-policy statements from concrete S3, Secrets Manager, DynamoDB and
Lambda ARNs. It is not used to infer labels; the graph, oracle and evaluation
protocol are implemented locally. No live AWS account, PMapper or external
security scanner is required to reproduce an experiment.

## Dataset and protocol

The five risk families are:

- `wildcard_action`
- `wildcard_resource`
- `missing_condition`
- `cross_assume`: source `sts:AssumeRole` permission **and** target-role trust
  permission are both required.
- `passrole_lambda`: source `iam:PassRole` permission, `lambda:CreateFunction`
  permission and a sensitive target role are all required.

`combined` accounts include all five risks in one policy. The binary target is
balanced at the **account** level (50% `none`, 50% risky): the individual
families remain present and `combined` is oversampled to represent realistic
multi-step exposure. The model is trained and evaluated only on the designated
`pol-dev` policy of each account; the other policies are graph context, never
extra easy healthy examples that could inflate accuracy.

The standalone risk scenarios are sampled equally. Every family also appears
in the same `combined` scenario, so `passrole_lambda` is not underrepresented
relative to the other families in the generated splits. Its near-zero OOD
detection is therefore treated as a generalization limitation, not as a class
balancing problem; broader PassRole/Lambda patterns are a future extension.
The `missing_condition` challenge accounts also change the risky S3 operation
from `s3:GetObject` in the standard template to `s3:PutObject`, so their weak
OOD evidence recovery is a robustness gap across action patterns.

`none` accounts are not empty. Every primary policy has safe syntactic
lookalikes: wildcard actions/resources cancelled by explicit `Deny`, sensitive
access cancelled by `Deny`, blocked trust, constrained `PassRole`, and trusted
context conditions (`MFA`, office network, organisation ID). For each risk
family, an equivalent scaffold statement is *replaced* rather than appended.
Consequently policy length, the count of local action patterns and target-role
topology cannot alone encode the label.

Every transformation is recorded in the generated account under `mutations`:
its operator, parameters, introduced statement IDs and expected outcome are
saved. The semantic oracle does not consume this field. `audit.py` independently
verifies that each risk transformation has an oracle witness and that every
safe control has none. This provides ground truth for a later XAI recovery
evaluation.

Every generated account receives one of two structural templates:

- **standard**: used only for training, validation and IID test;
- **challenge**: held out exclusively for structural OOD testing. It changes
  actions (`s3:*`), ARN shapes, target roles, target services and policy noise.

All splits are account-disjoint. `data/manifest.json` records the seed, Policy
Sentry version and SHA-256 checksums for every account and the split file.
`audit.py` verifies these hashes, template isolation, labels and witnesses
before training begins.

## Scope

Supported semantics are identity policies, role trust policies, explicit Deny
precedence, wildcard matching, a compact action/resource service compatibility
guard, and the conditions `mfa`, `source_ip`, `principal_org_id` and
`passed_to_service`. The `iam:PassRole` + Lambda rule is explicitly scoped to
this corpus. The implementation does **not** claim to replicate all AWS IAM
semantics: resource policies, SCPs, permission boundaries, session policies,
organisation controls and arbitrary IAM conditions are excluded.

## Graph and metrics

The heterogeneous graph uses principals, policies, statements, actions,
resources and conditions. It includes directed permission links, reverse links
and explicit semantic links from `sts:AssumeRole` / `iam:PassRole` statements
to their target role. Resource nodes flag only generic facts such as “sensitive
resource” and “role ARN”; no oracle result or mutation label is used as a node
feature. The models are relation-specific GraphSAGE and GAT encoders with
residual layers and layer normalisation.

Condition features distinguish the presence of a `passed_to_service` constraint
from its value, including whether that value is `lambda.amazonaws.com`. This
lets the graph distinguish the scoped Lambda privilege-escalation pattern from
safe PassRole statements constrained to another service.

Never present a single perfect score as a final claim. `training_report.json`
reports, separately for `test_iid` and `test_ood`:

- accuracy and balanced accuracy;
- precision, recall and F1;
- ROC-AUC, average precision and Brier score;
- the confusion matrix;
- per-family designated-policy alerts, missed risks and false alerts.

Both thresholds are selected only from validation probabilities by maximising
validation F1 over observed scores: one for policy risk and one for statement
evidence. The evidence label is the recorded mutation-statement identifier,
used only as a training target and never as a graph feature. The OOD result is
the more informative robustness result. A lower score there is useful evidence
about what the model has not learned to generalise to.

Family-level XAI reports make the primary criterion explicit: exact statement
mask recovery for `cross_assume` and `combined`, where multiple linked
statements can jointly support a finding; counterfactual faithfulness drop for
the syntax-oriented families. Faithfulness is calculated only for detected
policies with nonempty explanations, and must be read alongside detection
coverage. The generator and audit also require every evidence statement ID to
match an active designated-policy statement in the corresponding oracle
witness. In particular, poor `missing_condition` OOD scores indicate model
generalization failure, not a stale or deleted evidence label.

## Run

Use Python 3.10+ in a clean environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python pipeline.py --root . --accounts 5600 --epochs 120 --layers 5
```

Or execute each stage explicitly:

```powershell
python generator.py --out data --accounts 5600 --data-seed 7 --split-seed 10010 --reset
python audit.py --data data
python baselines.py --data data --out artifacts/baselines.json
python train.py --data data --out artifacts --model sage --layers 5 --epochs 120 --patience 25
python explain.py --data data --checkpoint artifacts/model.pt --split test_ood
python sweep.py --data data --out artifacts/final_sweep --phase final --models sage gat --layers 5
python xai_report.py --out artifacts/final_sweep
python -m pytest -q tests -p no:cacheprovider
```

`data/` and `artifacts/` are generated, local outputs and are excluded from
version control. Recreate them after modifying a mutation, the Policy Sentry
version, or the oracle.

## Notebooks

The reproducible notebooks are available in [`notebooks/`](notebooks/):

- [`01_data_exploration.ipynb`](notebooks/01_data_exploration.ipynb) explores
  generated accounts, splits, risk families, and graph-size statistics;
- [`02_graph_visualization.ipynb`](notebooks/02_graph_visualization.ipynb)
  visualizes a generated account as a compact principal-policy graph;
- [`03_results.ipynb`](notebooks/03_results.ipynb) compares model and XAI
  metrics across validation, IID test, and structural-OOD test splits.

After installing the dependencies, launch Jupyter from the project root:

```powershell
jupyter notebook notebooks
```

Les notebooks recherchent automatiquement la racine du projet. Il faut donc
d'abord générer `data/` avec `generator.py` et disposer d'une campagne dans
`artifacts/` pour obtenir tous les graphiques.

## Explanation output

`artifacts/test_ood_explanations.json` explicitly separates a model alert from
oracle confirmation. A dedicated statement-evidence head selects a variable
number of statements with a threshold frozen on validation; it does **not** use
the oracle mutation count to decide how many statements to show. The report
then measures recovery precision/recall/F1 and validates each nonempty mask
with two structural counterfactuals: remove the selected statements
(*faithfulness*) and retain only them (*sufficiency*). This is an auditable
local check, not a claim of a globally minimal causal explanation.

Run `xai_report.py` after a completed multi-seed campaign to export
`xai_family_runs.csv`, `xai_family_summary.csv` and a LaTeX table. They report
each risk family separately and split simple policies from `combined` policies.
The report exposes explanations with no positive probability drop rather than
hiding them in a single aggregate faithfulness average.
