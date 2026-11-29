"""Reconcile a completed MASSIVE comparison from saved labels, without fitting or inferring."""

import argparse
from collections import Counter
from contextlib import closing
from decimal import Decimal
import hashlib
import json
import math
from pathlib import Path
import sqlite3


def require(test, message):
    if not test:
        raise ValueError(message)


def exact_table(left, right):
    counts = Counter(zip(left, right, strict=True))
    b, c = counts[True, False], counts[False, True]
    n = b + c
    numerator = 2 * sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return {
        "both_correct": counts[True, True],
        "left_only": b,
        "right_only": c,
        "both_incorrect": counts[False, False],
        "p_two_sided": min(1, numerator / (2**n)),
    }


def verify(plan, report, snapshot, database):
    require(report["phase"] == plan["phase"] == "final", "requires final report")
    require(report["plan_id"] == plan["plan_id"], "report bound to a different plan")
    require(report["all_usage_confirmed"], "complete pricing is required for this release")
    require(report["ledger_audit"]["verified"], "dispatch accounting audit missing")
    manifest = json.loads((snapshot / "snapshot.json").read_bytes())
    require(manifest["snapshot_id"] == plan["snapshot_id"], "snapshot differs from plan")
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        require(
            db.execute("SELECT plan_id FROM study").fetchone() == (plan["plan_id"],),
            "database differs from plan",
        )
        paid = {
            k: (json.loads(a), c)
            for k, a, c in db.execute("SELECT id,answer,cost FROM calls WHERE status='confirmed'")
        }
        local = {
            k: json.loads(v)
            for k, v in db.execute("SELECT id,result FROM local_rows WHERE result IS NOT NULL")
        }
    raw_rows = json.loads((snapshot / "test.json").read_bytes())
    encoded = json.dumps(
        raw_rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()
    require(
        hashlib.sha256(encoded).hexdigest() == plan["data_sha256"]["test"], "changed sealed rows"
    )
    gold = {r["id"]: r["label"] for r in raw_rows}
    require(
        len(gold) == plan["rows"] and set(paid) == set(local) == set(gold), "incomplete fixed IDs"
    )
    methods = ("local", "teacher", "cascade")
    flags = {name: [] for name in methods}
    costs = Counter()
    calls = Counter()
    correct_by_route = {k: Counter() for k in ("referred", "singleton")}
    sizes = Counter()
    covered = 0
    for key, truth in gold.items():
        row = local[key]
        answer, units = paid[key]
        referred = row["set_size"] != 1
        label = row["singleton"] if not referred else answer["label"]
        choices = (row["predicted"], answer["label"], label)
        bucket = correct_by_route["referred" if referred else "singleton"]
        bucket["rows"] += 1
        for name, prediction in zip(methods, choices, strict=True):
            right = prediction == truth
            flags[name].append(right)
            bucket[name + "_correct"] += right
        sizes[str(row["set_size"])] += 1
        covered += row["covered"]
        costs["teacher"] += units
        calls["teacher"] += 1
        if referred:
            costs["cascade"] += units
            calls["cascade"] += 1
    metrics = report["results"]
    for name in methods:
        saved = metrics["methods"][name]
        require(
            saved["rows"] == len(gold) and saved["correct"] == sum(flags[name]),
            "invalid accuracy count",
        )
        require(saved["accuracy"] == sum(flags[name]) / len(gold), "invalid accuracy")
        require(
            Decimal(saved["confirmed_api_yuan"]) == Decimal(costs[name]) / 100_000_000,
            "invalid method cost",
        )
        require(saved["dispatched_calls"] == calls[name], "invalid method call count")
    require(
        metrics["covered"] == covered and metrics["set_size_counts"] == dict(sizes),
        "invalid set coverage",
    )
    require(metrics["referred"] == calls["cascade"], "invalid referral rate")
    for a, b in (("local", "teacher"), ("local", "cascade"), ("teacher", "cascade")):
        expected = exact_table(flags[a], flags[b])
        actual = metrics["paired"][a + "_vs_" + b]
        require(set(actual) == set(expected), "invalid paired table schema")
        require(
            all(actual[k] == expected[k] for k in expected if k != "p_two_sided")
            and math.isclose(
                actual["p_two_sided"], expected["p_two_sided"], rel_tol=1e-12, abs_tol=1e-14
            ),
            "invalid paired table",
        )
    return {
        "verified": True,
        "plan_id": plan["plan_id"],
        "rows": len(gold),
        "correct_by_route": correct_by_route,
        "verified_method_costs": True,
        "verified_set_counts": True,
        "verified_exact_paired_tables": 3,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "report", "snapshot", "database"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            verify(
                json.loads(args.plan.read_bytes()),
                json.loads(args.report.read_bytes()),
                args.snapshot,
                args.database,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
