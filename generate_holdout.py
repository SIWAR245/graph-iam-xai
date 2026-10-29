from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from collections import Counter
from pathlib import Path

from generator import (
    HEALTHY_PROFILES,
    HOLDOUT_TEMPLATE,
    _scenario_schedule,
    build_account,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("data_experiment_3_holdout"))
    parser.add_argument("--reference-accounts", type=int, default=5600, help="OOD counts per scenario follow this corpus size")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.out.exists():
        shutil.rmtree(args.out)
    (args.out / "accounts").mkdir(parents=True)
    scenarios = [scenario for scenario, template in _scenario_schedule(args.reference_accounts) if template == "challenge"]
    rng = random.Random(args.seed)
    ids, hashes = [], {}
    for index, scenario in enumerate(scenarios):
        account = build_account(index, scenario, HOLDOUT_TEMPLATE, rng.choice(HEALTHY_PROFILES), topology_seed=rng.randrange(2**31))
        path = args.out / "accounts" / f"{account['account_id']}.json"
        path.write_text(json.dumps(account, indent=2, sort_keys=True), encoding="utf-8")
        hashes[account["account_id"]] = hashlib.sha256(path.read_bytes()).hexdigest()
        ids.append(account["account_id"])
    rng.shuffle(ids)
    splits = {"train": [], "validation": [], "test_iid": [], "test_ood": ids}
    (args.out / "splits.json").write_text(json.dumps(splits, indent=2, sort_keys=True), encoding="utf-8")
    summary = {"n_accounts": len(ids), "seed": args.seed, "template": HOLDOUT_TEMPLATE, "scenario_counts": dict(Counter(scenarios))}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    (args.out / "manifest.json").write_text(json.dumps({"schema": "iam-graph-xai-v2/4-holdout", "summary": summary, "account_sha256": hashes}, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
