"""Make a blinded queue from existing teacher responses and out-of-group local predictions."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from textlab.chinese import save_estimator, train_estimator
from textlab.chinese_data import nonempty, normalized, open_partition
from textlab.dataflow import canonical, immutable, read_json, sha


def indexed_answers(rows: list, expected_ids: set, labels: list) -> dict:
    if not isinstance(rows, list):
        raise ValueError("answers must be a list")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("expected answer objects")
        key = nonempty(row, "id")
        if key in indexed or nonempty(row, "label") not in labels:
            raise ValueError("duplicate answer or unknown label")
        indexed[key] = row
    if set(indexed) != expected_ids:
        raise ValueError("answers must cover exactly the requested IDs")
    return indexed


def review_sheet(plan: dict, train: list[dict], labels: list) -> tuple[dict, dict]:
    source = {row["id"]: row for row in train}
    queue_id = sha(canonical(plan))
    # Source IDs can encode a class or expose adjacent rows from the same intent.
    # Keep the deterministic salt private and order the public sheet by the blind ID.
    blind = plan.get("format") == "blind-review-v2"
    private_salt = sha(canonical(["review-row-ids", plan]))
    public_to_source = {}
    rows = []
    for decision in plan["decisions"]:
        if decision["local"] != decision["teacher"]:
            key = decision["id"]
            public_id = sha(canonical([private_salt, key])) if blind else key
            public_to_source[public_id] = key
            rows.append({"id": public_id, "text": source[key]["text"]})
    if blind:
        rows.sort(key=lambda row: row["id"])
    return {"queue_id": queue_id, "labels": labels, "rows": rows}, public_to_source


def make_queue(root: Path, teacher_path: Path, output: Path, folds: int = 3) -> dict:
    manifest, train = open_partition(root, "train")
    labels = manifest["task"]["labels"]
    teacher = read_json(teacher_path)
    if not isinstance(teacher, dict) or teacher.get("snapshot_id") != manifest["snapshot_id"]:
        raise ValueError("teacher responses belong to a different training snapshot")
    nonempty(teacher, "model")
    if not re.fullmatch(r"[a-f0-9]{64}", nonempty(teacher, "prompt_sha256")):
        raise ValueError("expected the SHA-256 of the teacher prompt")
    answers = indexed_answers(teacher["rows"], {row["id"] for row in train}, labels)
    if not 2 <= folds <= len({row["group"] for row in train}):
        raise ValueError("invalid number of group folds")
    seed = manifest["task"]["seed"]
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    fold_inputs = (
        np.zeros(len(train)),
        [row["label"] for row in train],
        [row["group"] for row in train],
    )
    decisions = []
    for fold, (fit_indices, heldout_indices) in enumerate(splitter.split(*fold_inputs)):
        fit_rows = [train[i] for i in fit_indices]
        if {row["label"] for row in fit_rows} != set(labels):
            raise ValueError("out-of-fold training partition lacks a declared class")
        features, classifier = train_estimator(fit_rows, seed)
        heldout = [train[i] for i in heldout_indices]
        local = classifier.predict(features.transform(normalized(row["text"]) for row in heldout))
        for row, local_label in zip(heldout, local, strict=True):
            decisions.append(
                {
                    "id": row["id"],
                    "fold": fold,
                    "local": str(local_label),
                    "teacher": answers[row["id"]]["label"],
                }
            )
    decisions.sort(key=lambda row: row["id"])
    plan = {
        "format": "blind-review-v2",
        "snapshot_id": manifest["snapshot_id"],
        "teacher_model": teacher["model"],
        "teacher_prompt_sha256": teacher["prompt_sha256"],
        "teacher_responses_sha256": sha(canonical(teacher)),
        "folds": folds,
        "decisions": decisions,
    }
    sheet, _mapping = review_sheet(plan, train, labels)
    queue_id = sheet["queue_id"]
    immutable(output / "queue-identity.json", queue_id)
    immutable(output / "decisions.json", plan)
    immutable(output / "review.json", sheet)
    return {"queue_id": queue_id, "disagreements": len(sheet["rows"]), "train_rows": len(train)}


def fit_reviewed(root: Path, queue_dir: Path, reviews: Path, output: Path) -> dict:
    manifest, train = open_partition(root, "train")
    plan = read_json(queue_dir / "decisions.json")
    queue_id = sha(canonical(plan))
    if (
        plan["snapshot_id"] != manifest["snapshot_id"]
        or read_json(queue_dir / "queue-identity.json") != queue_id
    ):
        raise ValueError("queue identity mismatch")
    result = read_json(reviews)
    if result.get("queue_id") != queue_id:
        raise ValueError("review answers belong to a different queue")
    decisions = {row["id"]: row for row in plan["decisions"]}
    labels = manifest["task"]["labels"]
    sheet, public_to_source = review_sheet(plan, train, labels)
    if read_json(queue_dir / "review.json") != sheet:
        raise ValueError("review sheet differs from frozen decisions and training texts")
    answers = indexed_answers(result["rows"], set(public_to_source), labels)
    human = {public_to_source[public_id]: answer for public_id, answer in answers.items()}
    used = []
    excluded = 0
    for row in train:
        key = row["id"]
        if key in human:
            nonempty(human[key], "reason")
            used.append({**row, "label": human[key]["label"]})
        elif decisions[key]["teacher"] == row["label"]:
            used.append(row)
        else:
            # Two matching suggestions contradict the public reference label.
            # Do not turn the suggestions into gold or widen the human queue.
            excluded += 1
    source = {
        "type": "public-reference-and-disagreement-review",
        "queue_id": queue_id,
        "reviews_sha256": sha(canonical(result)),
        "used_training_sha256": sha(canonical(used)),
        "reviewed": len(human),
        "reference_confirmed": len(used) - len(human),
        "excluded_joint_conflict": excluded,
    }
    return {**save_estimator(manifest, used, source, output), **source}
