from __future__ import annotations

import argparse
import itertools
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from audit import load_accounts
from explain import _load_model, _remove_statements, policy_probability
from semantics import findings_for_policy


def _families(account: dict[str, Any], policy_id: str) -> set[str]:
    return {finding["family"] for finding in findings_for_policy(account, policy_id)}


def _group(record: dict[str, Any]) -> str:
    families = record["oracle_families"]
    return "combined" if len(families) > 1 else (families[0] if families else "none")


def check_alert(model, threshold: float, account: dict[str, Any], record: dict[str, Any]) -> dict[str, Any]:
    policy_id = record["policy_id"]
    selected = list(record["explanation_statement_ids"])
    before = _families(account, policy_id)

    # Irredundancy: removing each selected statement alone removes a finding.
    families_removed = {}
    for statement_id in selected:
        after = _families(_remove_statements(account, {statement_id}), policy_id)
        families_removed[statement_id] = sorted(before - after)

    # Every nonempty subset of the selection: does removing it remove every
    # oracle finding, and does it bring the model below its threshold?
    subsets = [
        frozenset(subset)
        for size in range(1, len(selected) + 1)
        for subset in itertools.combinations(selected, size)
    ]
    oracle_kills = {}
    model_kills = {}
    for subset in subsets:
        counterfactual = _remove_statements(account, set(subset))
        oracle_kills[subset] = not _families(counterfactual, policy_id)
        model_kills[subset] = policy_probability(model, counterfactual, policy_id) < threshold
    full = frozenset(selected)
    agreements = sum(oracle_kills[s] == model_kills[s] for s in subsets)

    def smallest(kills: dict[frozenset, bool]) -> int | None:
        sizes = [len(s) for s, killed in kills.items() if killed]
        return min(sizes) if sizes else None

    single_model_necessary = {
        statement_id: model_kills[frozenset([statement_id])] for statement_id in selected
    }
    return {
        "account_id": record["account_id"],
        "group": _group(record),
        "selected": selected,
        "ground_truth": record["ground_truth_statement_ids"],
        "oracle_families_before": sorted(before),
        "families_removed_by_each_statement": families_removed,
        "irredundant_oracle": all(families_removed.values()),
        "oracle_full_removal_removes_all": oracle_kills[full],
        "model_full_removal_removes_alert": model_kills[full],
        "subsets_tested": len(subsets),
        "subset_agreement": agreements,
        "smallest_removal_oracle": smallest(oracle_kills),
        "smallest_removal_model": smallest(model_kills),
        "model_alert_removed_by_each_statement": single_model_necessary,
    }


def summarise(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(values: list[bool]) -> float | None:
        return round(sum(values) / len(values), 4) if values else None

    def block(items: list[dict[str, Any]]) -> dict[str, Any]:
        statements = [len(v) > 0 for r in items for v in r["families_removed_by_each_statement"].values()]
        model_single = [v for r in items for v in r["model_alert_removed_by_each_statement"].values()]
        return {
            "explanations": len(items),
            "selected_statements": len(statements),
            "statement_necessary_oracle": rate(statements),
            "explanation_irredundant_oracle": rate([r["irredundant_oracle"] for r in items]),
            "full_removal_removes_all_findings": rate([r["oracle_full_removal_removes_all"] for r in items]),
            "full_removal_removes_alert": rate([r["model_full_removal_removes_alert"] for r in items]),
            "statement_removal_removes_alert": rate(model_single),
            "subsets_tested": sum(r["subsets_tested"] for r in items),
            "subset_agreement_oracle_model": round(
                sum(r["subset_agreement"] for r in items) / max(1, sum(r["subsets_tested"] for r in items)), 4),
            "same_smallest_removal_size": rate(
                [r["smallest_removal_oracle"] == r["smallest_removal_model"] for r in items]),
            "smallest_removal_size_oracle": sorted({r["smallest_removal_oracle"] for r in items}, key=str),
        }

    by_group: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_group[row["group"]].append(row)
    return {"all": block(rows) if rows else None, "by_family": {g: block(v) for g, v in sorted(by_group.items())}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", type=Path, required=True, help="run directory containing model.pt")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--split", default="test_ood", help="label stored in the output (test_ood, holdout, ...)")
    parser.add_argument("--explanations", type=Path, default=None, help="explanation records; default <run>/<split>_xai.json")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)

    model, threshold, _ = _load_model(args.run / "model.pt")
    explanations_path = args.explanations or args.run / f"{args.split}_xai.json"
    records = json.loads(explanations_path.read_text(encoding="utf-8"))["explanations"]
    records = [r for r in records if r["model_alert"] and r["explanation_statement_ids"]]
    accounts = {a["account_id"]: a for a in load_accounts(args.data)}

    rows = [check_alert(model, threshold, accounts[r["account_id"]], r) for r in records]
    result = {
        "run": str(args.run),
        "data": str(args.data),
        "split": args.split,
        "explanations_file": str(explanations_path),
        "policy_threshold": threshold,
        "summary": summarise(rows),
        "rows": rows,
    }
    out = args.out or Path("artifacts/minimality") / args.run.relative_to("artifacts") / f"{args.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"out": str(out), **result["summary"]}, indent=2))


if __name__ == "__main__":
    main()
