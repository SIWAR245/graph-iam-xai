"""Run the v8 experimental campaign: main model, baselines and ablations.

Every configuration is trained on the same frozen dataset with the same
validation-only model selection and threshold rules.  The dataset is audited
once at the start of the campaign instead of once per run.

Outputs, one directory per run::

    artifacts/v8/<config>/seed_<seed>/
        model.pt, training_report.json,
        validation_xai.json, test_iid_xai.json, test_ood_xai.json

``summarize.py`` aggregates these directories into tables and LaTeX.

Example::

    python experiments.py --data data --out artifacts/v8 --configs main rgcn gcn
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

from audit import audit_dataset
from explain import explain_split
from train import train

DEFAULT_SEEDS = (7, 17, 29, 43, 59)

# name -> keyword arguments of train.train
CONFIGS: dict[str, dict[str, Any]] = {
    # Proposed model (thesis Chapter 3): relation-aware residual GAT, two heads.
    "main": {"model_name": "gat", "num_layers": 3, "evidence_loss_weight": 0.5},
    # Architecture baselines (thesis Section 3.10).
    "rgcn": {"model_name": "rgcn", "num_layers": 3, "evidence_loss_weight": 0.5},
    "gcn": {"model_name": "gcn", "num_layers": 3, "evidence_loss_weight": 0.5},
    "sage": {"model_name": "sage", "num_layers": 3, "evidence_loss_weight": 0.5},
    # GAT without the evidence head; explained post hoc by posthoc.py.
    "gat_beta0": {"model_name": "gat", "num_layers": 3, "evidence_loss_weight": 0.0},
    # Evidence-loss weight sensitivity.
    "gat_beta0.25": {"model_name": "gat", "num_layers": 3, "evidence_loss_weight": 0.25},
    "gat_beta1": {"model_name": "gat", "num_layers": 3, "evidence_loss_weight": 1.0},
    # Depth.
    "gat_L2": {"model_name": "gat", "num_layers": 2, "evidence_loss_weight": 0.5},
    "gat_L5": {"model_name": "gat", "num_layers": 5, "evidence_loss_weight": 0.5},
    # Configurations at the depth selected on validation (L = 5).
    "rgcn_L5": {"model_name": "rgcn", "num_layers": 5, "evidence_loss_weight": 0.5},
    "gcn_L5": {"model_name": "gcn", "num_layers": 5, "evidence_loss_weight": 0.5},
    "gat_L5_beta0": {"model_name": "gat", "num_layers": 5, "evidence_loss_weight": 0.0},
    "gat_L5_no_semantic_links": {"model_name": "gat", "num_layers": 5, "evidence_loss_weight": 0.5, "ablation": "no_semantic_links"},
    "gat_L5_no_features": {"model_name": "gat", "num_layers": 5, "evidence_loss_weight": 0.5, "ablation": "no_structural_features"},
    # Relational-justification experiments.
    "deepsets_policy": {"model_name": "deepsets", "num_layers": 1, "evidence_loss_weight": 0.5},
    "gat_L5_policy_subgraph": {"model_name": "gat", "num_layers": 5, "evidence_loss_weight": 0.5, "ablation": "designated_policy_only"},
    # Representation ablations.
    "abl_no_features": {"model_name": "gat", "num_layers": 3, "evidence_loss_weight": 0.5, "ablation": "no_structural_features"},
    "abl_no_semantic_links": {"model_name": "gat", "num_layers": 3, "evidence_loss_weight": 0.5, "ablation": "no_semantic_links"},
}

COMMON = {"epochs": 80, "patience": 20, "hidden_dim": 64, "dropout": 0.2, "learning_rate": 0.003, "batch_size": 32, "heads": 2}


def run_one(data_dir: Path, out_root: Path, config: str, seed: int, *, xai_splits: tuple[str, ...]) -> dict[str, Any]:
    run_dir = out_root / config / f"seed_{seed}"
    done = run_dir / "done.json"
    if done.exists():
        return json.loads(done.read_text(encoding="utf-8"))
    start = time.perf_counter()
    kwargs = {**COMMON, **CONFIGS[config]}
    report = train(data_dir, run_dir, model_seed=seed, skip_audit=True, **kwargs)
    timings: dict[str, float] = {"train_seconds": round(time.perf_counter() - start, 2)}
    for split in xai_splits:
        split_start = time.perf_counter()
        explain_split(data_dir, run_dir / "model.pt", run_dir / f"{split}_xai.json", split, designated_only=True, skip_audit=True)
        timings[f"explain_{split}_seconds"] = round(time.perf_counter() - split_start, 2)
    summary = {
        "config": config,
        "seed": seed,
        "kwargs": kwargs,
        "best_epoch": report["best_epoch"],
        "epochs_completed": report["epochs_completed"],
        "test_iid_f1": report["test_iid"]["policy_metrics"]["f1"],
        "test_ood_f1": report["test_ood"]["policy_metrics"]["f1"],
        "timings": timings,
    }
    done.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/v8"))
    parser.add_argument("--configs", nargs="+", default=["main"], choices=sorted(CONFIGS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--xai-splits", nargs="+", default=["validation", "test_iid", "test_ood"])
    parser.add_argument("--skip-audit", action="store_true", help="the dataset was already audited")
    parser.add_argument("--threads", type=int, default=1, help="torch intra-op threads per process")
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    if not args.skip_audit:
        audit_dataset(args.data)
    for config in args.configs:
        for seed in args.seeds:
            summary = run_one(args.data, args.out, config, seed, xai_splits=tuple(args.xai_splits))
            print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
