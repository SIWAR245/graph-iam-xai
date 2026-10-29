from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

ARTIFACTS = Path("artifacts")


def _checkpoints() -> list[Path]:
    return sorted(ARTIFACTS.glob("experiment_3/*/seed_*/model.pt")) + sorted(
        ARTIFACTS.glob("experiment_3_dataseed*/*/seed_*/model.pt")
    )


def evaluate(data_dir: Path, out_root: Path) -> None:
    from explain import explain_split  # imports torch; not needed for --report-only

    for checkpoint in _checkpoints():
        run = checkpoint.parent.relative_to(ARTIFACTS)
        output = out_root / run / "holdout_xai.json"
        if output.exists():
            continue
        explain_split(data_dir, checkpoint, output, "test_ood", designated_only=True, skip_audit=True)
        print("evaluated", run, flush=True)


def _family_summary(explanations: list[dict[str, Any]], scenarios: dict[str, str]) -> tuple[float, int, dict[str, list[Any]]]:
    """Return (F1, false alerts, {family: ["detected/n", "exact k/detected", mean Fid+]})."""
    counts: dict[str, dict[str, Any]] = defaultdict(lambda: {"n": 0, "detected": 0, "exact": 0, "fid": []})
    false_alerts = 0
    for item in explanations:
        if not item["oracle_confirmed"]:
            false_alerts += int(item["model_alert"])
            continue
        family = counts[scenarios[item["account_id"]]]
        family["n"] += 1
        if not item["model_alert"]:
            continue
        family["detected"] += 1
        family["exact"] += set(item["explanation_statement_ids"]) == set(item["ground_truth_statement_ids"])
        drop = (item.get("counterfactual_validation") or {}).get("faithfulness_probability_drop")
        if drop is not None:
            family["fid"].append(drop)
    true_positives = sum(c["detected"] for c in counts.values())
    misses = sum(c["n"] - c["detected"] for c in counts.values())
    f1 = round(2 * true_positives / (2 * true_positives + false_alerts + misses), 3)
    families = {
        name: [
            f"{c['detected']}/{c['n']}",
            f"exact {c['exact']}/{max(1, c['detected'])}",
            round(sum(c["fid"]) / len(c["fid"]), 2) if c["fid"] else None,
        ]
        for name, c in sorted(counts.items())
    }
    return f1, false_alerts, families


def report(data_dir: Path, out_root: Path) -> list[list[Any]]:
    scenarios = {
        path.stem: json.loads(path.read_text(encoding="utf-8"))["metadata"]["primary_scenario"]
        for path in (data_dir / "accounts").glob("*.json")
    }
    rows = []
    for path in sorted(out_root.glob("**/holdout_xai.json")):
        explanations = json.loads(path.read_text(encoding="utf-8"))["explanations"]
        f1, false_alerts, families = _family_summary(explanations, scenarios)
        run = str(path.parent.relative_to(out_root))
        rows.append([run, f1, false_alerts, families])
        print(f"{run}: F1 {f1}, false alerts {false_alerts}")
        for family, values in families.items():
            print("   ", family, *values)
    (out_root / "summary.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, default=Path("data_experiment_3_holdout"))
    parser.add_argument("--out", type=Path, default=ARTIFACTS / "experiment_3_holdout")
    parser.add_argument("--report-only", action="store_true", help="only rebuild summary.json from existing evaluations")
    args = parser.parse_args()
    if not args.report_only:
        evaluate(args.data, args.out)
    report(args.data, args.out)


if __name__ == "__main__":
    main()
