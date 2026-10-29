from __future__ import annotations

import argparse
import json
from pathlib import Path

from audit import audit_dataset
from baselines import run_baselines
from explain import explain_split
from generator import generate_dataset
from train import train


def run_pipeline(
    root: Path,
    accounts: int = 240,
    epochs: int = 120,
    data_seed: int = 7,
    split_seed: int = 10_010,
    model_seed: int = 7,
    model_name: str = "sage",
    batch_size: int = 32,
    num_layers: int = 5,
) -> dict[str, object]:
    data_dir = root / "data"
    artifacts_dir = root / "artifacts"
    generation = generate_dataset(data_dir, accounts, data_seed, reset=True, split_seed=split_seed)
    audit = audit_dataset(data_dir)
    baselines = run_baselines(data_dir, artifacts_dir / "baselines.json")
    training = train(data_dir, artifacts_dir, epochs=epochs, model_name=model_name, model_seed=model_seed, batch_size=batch_size, num_layers=num_layers)
    explanations = explain_split(data_dir, artifacts_dir / "model.pt", artifacts_dir / "test_ood_explanations.json", "test_ood")
    return {
        "generation": generation,
        "audit": audit,
        "baselines": baselines,
        "training": training,
        "explanations": len(explanations["explanations"]),
        "xai_metrics": explanations["xai_metrics"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    parser.add_argument("--accounts", type=int, default=240)
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--data-seed", type=int, default=7)
    parser.add_argument("--split-seed", type=int, default=10010)
    parser.add_argument("--model-seed", type=int, default=7)
    parser.add_argument("--model", choices=("sage", "gat"), default="sage")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--layers", type=int, default=5)
    args = parser.parse_args()
    print(json.dumps(run_pipeline(args.root, args.accounts, args.epochs, args.data_seed, args.split_seed, args.model_seed, args.model, args.batch_size, args.layers), indent=2))


if __name__ == "__main__":
    main()
