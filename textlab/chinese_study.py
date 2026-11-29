"""Freeze, run once, and replay a Chinese intent study under a phase-specific CNY cap."""

import argparse
import asyncio
from collections import Counter
from decimal import Decimal
import os
import json
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy
import sklearn

from textlab import chinese_ledger as funding
from textlab import chinese_teacher as teacher
from textlab.chinese import load_model, predict_rows
from textlab.chinese_audit import audit_ledger
from textlab.chinese_data import open_manifest, open_partition
from textlab.chinese_review import fit_resolved
from textlab.chinese_stats import calibrate, comparison, prediction_sets
from textlab.comparison_budget import OFFPEAK_RATES, PEAK_RATES, PRICING_URL
from textlab.dataflow import canonical, immutable, read_json, sha

ROOT = Path(__file__).resolve().parents[1]
REGISTRY = Path.home() / "Library/Application Support/TextModelLab/chinese-studies"
PHASES = ("train-teacher", "final")
ALPHA = "0.10"


def sources(phase):
    names = [
        "chinese_study.py",
        "chinese_data.py",
        "chinese_ledger.py",
        "chinese_audit.py",
        "chinese_teacher.py",
        "llm_provider.py",
        "comparison_budget.py",
        "dataflow.py",
        "decision.py",
    ]
    if phase == "final":
        names += ["chinese.py", "chinese_stats.py"]
    return {name: sha((ROOT / "textlab" / name).read_bytes()) for name in names} | {
        "protocol": sha((ROOT / "docs/MASSIVE_FINAL_PLAN.md").read_bytes())
    }


def versions():
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "sklearn": sklearn.__version__,
    }


def freeze(root, phase, cap, concurrency, *, scope="all", model_dir=None):
    manifest, train = open_partition(root, "train")
    labels = manifest["task"]["labels"]
    if phase not in PHASES or not 1 <= concurrency <= 8 or funding.amount_units(cap) <= 0:
        raise ValueError("invalid phase, budget or concurrency")
    plan = {
        "format": "chinese-experiment-v1",
        "phase": phase,
        "scope": scope,
        "task_id": manifest["task"]["task_id"],
        "snapshot_id": manifest["snapshot_id"],
        "data_sha256": manifest["data_sha256"],
        "cap_yuan": str(Decimal(str(cap))),
        "labels": labels,
        "system_prompt": teacher.system_prompt(labels),
        "endpoint": teacher.ENDPOINT,
        "model": teacher.MODEL,
        "parameters": {
            "temperature": 0,
            "max_tokens": 32,
            "thinking": "disabled",
            "response_format": "json_object",
        },
        "concurrency": concurrency,
        "source_sha256": sources(phase),
        "versions": versions(),
        "pricing": {
            "source": PRICING_URL,
            "checked": "2026-11-28",
            "peak_per_million": PEAK_RATES,
            "offpeak_per_million": OFFPEAK_RATES,
        },
    }
    if phase == "train-teacher":
        selected = teacher.cohort(train, labels, scope)
        plan.update(rows=len(selected), row_ids_sha256=sha(canonical([r["id"] for r in selected])))
        examples = selected
    else:
        if scope != "all" or model_dir is None:
            raise ValueError(
                "final evaluation requires the entire sealed partition and a fixed model"
            )
        model = load_model(model_dir)
        if model["snapshot_id"] != manifest["snapshot_id"] or model["labels"] != labels:
            raise ValueError("candidate belongs to a different data snapshot or label ordering")
        _, calibration = open_partition(root, "calibration")
        preds = predict_rows(model, calibration)
        thresholds = calibrate(
            [p["probabilities"] for p in preds],
            [labels.index(r["label"]) for r in calibration],
            ALPHA,
        )
        plan.update(
            rows=manifest["partitions"]["test"]["rows"],
            model_id=model["model_id"],
            training_source=model["training_source"],
            calibration=thresholds,
        )
        examples = train
    plan["dry_quote"] = teacher.dry_quote(
        plan["system_prompt"], [r["text"] for r in examples], plan["rows"]
    )
    return {**plan, "plan_id": sha(canonical(plan))}


def checked_plan(path, root, *, require_commit):
    if require_commit:
        rel = path.resolve().relative_to(ROOT)
        content = subprocess.run(
            ["git", "show", "HEAD:" + rel.as_posix()], cwd=ROOT, capture_output=True, check=True
        ).stdout
        if path.read_bytes() != content:
            raise ValueError("paid plan must match the file committed at HEAD")
    plan = read_json(path)
    if (
        plan["format"] != "chinese-experiment-v1"
        or plan["phase"] not in PHASES
        or sha(canonical({k: v for k, v in plan.items() if k != "plan_id"})) != plan["plan_id"]
        or plan["source_sha256"] != sources(plan["phase"])
        or plan["versions"] != versions()
    ):
        raise ValueError("frozen experiment identity or runtime changed")
    manifest = open_manifest(root)
    if (
        manifest["snapshot_id"] != plan["snapshot_id"]
        or manifest["data_sha256"] != plan["data_sha256"]
    ):
        raise ValueError("snapshot differs from the committed plan")
    return plan


def study_directory(plan, registry=REGISTRY):
    # The final attempt identity is the test content, independent of the plan filename,
    # budget, candidate or destination. Copying a plan cannot duplicate a test attempt.
    phase = plan["phase"]
    split = "test" if phase == "final" else "train"
    return registry / (phase + "-" + plan["data_sha256"][split])


def sealed_rows(root, plan):
    rows = read_json(root / "test.json")
    if sha(canonical(rows)) != plan["data_sha256"]["test"] or len(rows) != plan["rows"]:
        raise ValueError("sealed data differ from the frozen plan")
    return rows


def local_once(db, model, rows, plan):
    # Persist a chunk claim before inference. A crash leaves that chunk unknown;
    # resuming cannot re-score it or tune a new model against it.
    seen = {r[0] for r in db.execute("SELECT id FROM local_rows")}
    new = [r for r in rows if r["id"] not in seen]
    labels = plan["labels"]
    for i in range(0, len(new), 128):
        batch = new[i : i + 128]
        with db:
            db.executemany("INSERT INTO local_rows(id) VALUES(?)", [(r["id"],) for r in batch])
        predicted = predict_rows(model, batch)
        sets = prediction_sets(
            [p["probabilities"] for p in predicted], plan["calibration"]["threshold"]
        )
        updates = []
        for row, pred, members in zip(batch, predicted, sets, strict=True):
            indices = np.flatnonzero(members)
            result = {
                "predicted": pred["predicted"],
                "set_size": len(indices),
                "covered": bool(members[labels.index(row["label"])]),
                "singleton": labels[indices[0]] if len(indices) == 1 else None,
            }
            updates.append((canonical(result).decode(), row["id"]))
        with db:
            db.executemany("UPDATE local_rows SET result=? WHERE id=?", updates)


def execute(plan, root, key, *, model_dir=None, registry=REGISTRY, transport=None):
    if not teacher.valid_key(key):
        raise ValueError("invalid credential before claiming study")
    target = study_directory(plan, registry)
    with funding.study_db(target, plan["plan_id"]) as db:
        if plan["phase"] == "final":
            if model_dir is None:
                raise ValueError("supply the frozen model")
            model = load_model(model_dir)
            if model["model_id"] != plan["model_id"]:
                raise ValueError("candidate differs from committed model")
            rows = sealed_rows(root, plan)
            local_once(db, model, rows, plan)
        else:
            _, train = open_partition(root, "train")
            rows = teacher.cohort(train, plan["labels"], plan["scope"])
            if sha(canonical([r["id"] for r in rows])) != plan["row_ids_sha256"]:
                raise ValueError("teacher cohort differs from frozen IDs")
        summary = asyncio.run(funding.dispatch(db, rows, plan, key, transport=transport))
        return {"plan_id": plan["plan_id"], "planned_rows": plan["rows"], **summary}


def replay(plan, root, *, teacher_export=None, registry=REGISTRY):
    target = study_directory(plan, registry)
    if not (target / "study.sqlite").is_file():
        raise ValueError("no matching study attempt exists")
    with funding.study_db(target, plan["plan_id"]) as db:
        outputs = funding.saved_predictions(db)
        bill = funding.totals(db)
        info = {
            "plan_id": plan["plan_id"],
            "phase": plan["phase"],
            "model": plan["model"],
            "snapshot_id": plan["snapshot_id"],
            "budget_cny": plan["cap_yuan"],
            "planned_rows": plan["rows"],
            "usage": bill,
            "input_sha256": plan["data_sha256"],
            "provider_errors": dict(Counter(r["error"] for r in outputs.values() if r["error"])),
            "returned_models": dict(
                Counter(r["reported_model"] for r in outputs.values() if r["reported_model"])
            ),
        }
        info["all_usage_confirmed"] = bill["confirmed_calls"] == plan[
            "rows"
        ] and not funding.stopped(db)
        if plan["phase"] == "train-teacher":
            _, train = open_partition(root, "train")
            info["ledger_audit"] = audit_ledger(
                db, plan, teacher.cohort(train, plan["labels"], plan["scope"])
            )
            info["usable_labels"] = sum(r["label"] is not None for r in outputs.values())
            if teacher_export:
                if not info["all_usage_confirmed"]:
                    raise ValueError(
                        "cannot export a training cohort with missing or unknown calls"
                    )
                records = [
                    {
                        "id": key,
                        "label": r["label"],
                        "status": "ok" if r["label"] is not None else "abstained",
                    }
                    for key, r in outputs.items()
                ]
                immutable(
                    teacher_export,
                    {
                        "snapshot_id": plan["snapshot_id"],
                        "scope": plan["scope"],
                        "model": plan["model"],
                        "prompt_sha256": sha(plan["system_prompt"].encode()),
                        "plan_id": plan["plan_id"],
                        "rows": records,
                    },
                )
        else:
            if teacher_export:
                raise ValueError("test labels cannot be exported as training data")
            rows = sealed_rows(root, plan)
            info["ledger_audit"] = audit_ledger(db, plan, rows)
            cached = {
                r["id"]: json.loads(r["result"])
                for r in db.execute("SELECT id,result FROM local_rows WHERE result IS NOT NULL")
            }
            info.update(
                model_id=plan["model_id"],
                training_source=plan["training_source"],
                calibration=plan["calibration"],
                results=comparison(
                    [
                        {
                            "id": r["id"],
                            "gold": r["label"],
                            "local": cached.get(r["id"]),
                            "teacher": outputs.get(r["id"]),
                        }
                        for r in rows
                    ],
                    plan["rows"],
                ),
            )
        return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("freeze")
    prep.add_argument("--phase", choices=PHASES, required=True)
    prep.add_argument("--cap-yuan", required=True)
    prep.add_argument("--concurrency", type=int, choices=range(1, 9), default=4)
    prep.add_argument("--scope", choices=("one-per-label", "all"), default="all")
    run = commands.add_parser(
        "run", help="spend up to the committed phase cap; existing IDs never retry"
    )
    run.add_argument("--confirm-plan", required=True)
    read = commands.add_parser("report", help="replay saved predictions without model inference")
    read.add_argument("--out", type=Path, required=True)
    read.add_argument("--teacher-export", type=Path)
    for cmd in (prep, run, read):
        cmd.add_argument("--plan", type=Path, required=True)
        cmd.add_argument("--root", type=Path, required=True)
    for cmd in (prep, run):
        cmd.add_argument("--model", type=Path)
    adjudicate = commands.add_parser("fit-resolved")
    adjudicate.add_argument("--root", type=Path, required=True)
    adjudicate.add_argument("--queue", type=Path, required=True)
    adjudicate.add_argument(
        "--resolution", choices=("published-reference", "new-human"), required=True
    )
    adjudicate.add_argument("--reviews", type=Path)
    adjudicate.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        plan = freeze(
            args.root,
            args.phase,
            args.cap_yuan,
            args.concurrency,
            scope=args.scope,
            model_dir=args.model,
        )
        immutable(args.plan, plan)
        result = {"plan_id": plan["plan_id"], "rows": plan["rows"], "dry_quote": plan["dry_quote"]}
    elif args.command == "fit-resolved":
        result = fit_resolved(
            args.root, args.queue, args.out, resolution=args.resolution, reviews=args.reviews
        )
    else:
        plan = checked_plan(args.plan, args.root, require_commit=args.command == "run")
        if args.command == "run":
            if args.confirm_plan != plan["plan_id"]:
                parser.error("confirm the exact committed plan ID")
            key = os.environ.get("TEXTLAB_DEEPSEEK_API_KEY", "").strip()
            if not teacher.valid_key(key):
                parser.error(
                    "provide a header-safe TEXTLAB_DEEPSEEK_API_KEY in the process environment"
                )
            result = execute(plan, args.root, key, model_dir=args.model)
        else:
            result = replay(plan, args.root, teacher_export=args.teacher_export)
            immutable(args.out, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
