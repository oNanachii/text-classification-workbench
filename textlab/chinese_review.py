"""Make a blinded queue from existing teacher responses and out-of-group local predictions."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from textlab.chinese import save_estimator, train_estimator
from textlab.chinese_teacher import cohort
from textlab.chinese_data import nonempty, normalized, open_partition
from textlab.dataflow import canonical, immutable, read_json, sha


def indexed_answers(rows: list, expected_ids: set, labels: list, *, abstentions=False) -> dict:
    if not isinstance(rows, list):
        raise ValueError("answers must be a list")
    indexed = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("expected answer objects")
        key = nonempty(row, "id")
        abstained = abstentions and row.get("status") == "abstained" and row.get("label") is None
        if key in indexed or (not abstained and nonempty(row, "label") not in labels):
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
    scope = teacher.get("scope", "all")
    requested_ids = {r["id"] for r in cohort(train, labels, scope)}
    answers = indexed_answers(teacher["rows"], requested_ids, labels, abstentions=True)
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
        heldout = [train[i] for i in heldout_indices if train[i]["id"] in requested_ids]
        if not heldout:
            continue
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
        "scope": scope,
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
    if plan.get("scope", "all") != "all":
        raise ValueError("training a replacement model requires the complete teacher cohort")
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


def fit_resolved(root: Path, queue_dir: Path, output: Path, *, resolution, reviews=None) -> dict:
    """Learn from teacher consensus plus a declared adjudication source on disagreements."""
    manifest, train = open_partition(root, "train")
    plan = read_json(queue_dir / "decisions.json")
    queue_id = sha(canonical(plan))
    if (
        plan.get("scope", "all") != "all"
        or plan["snapshot_id"] != manifest["snapshot_id"]
        or read_json(queue_dir / "queue-identity.json") != queue_id
    ):
        raise ValueError("requires a complete teacher queue from the exact input snapshot")
    labels = manifest["task"]["labels"]
    sheet, lookup = review_sheet(plan, train, labels)
    if read_json(queue_dir / "review.json") != sheet:
        raise ValueError("review sheet differs from frozen inputs")
    public = resolution == "published-reference"
    if resolution not in {"published-reference", "new-human"} or public != (reviews is None):
        raise ValueError("new-human resolution requires independent written reviews")
    by_source = {}
    review_digest = None
    if not public:
        submitted = read_json(reviews)
        if submitted.get("queue_id") != queue_id:
            raise ValueError("reviews belong to a different queue")
        answers = indexed_answers(submitted["rows"], set(lookup), labels)
        for blind_id, answer in answers.items():
            nonempty(answer, "reason")
            by_source[lookup[blind_id]] = answer["label"]
        review_digest = sha(canonical(submitted))
    decisions = {row["id"]: row for row in plan["decisions"]}
    rows, changed = [], 0
    for sample in train:
        item = decisions[sample["id"]]
        if item["local"] == item["teacher"]:
            label = item["teacher"]
        else:
            label = sample["label"] if public else by_source[sample["id"]]
        changed += label != sample["label"]
        rows.append({**sample, "label": label})
    source = {
        "type": "teacher-consensus-with-adjudication",
        "resolution": resolution,
        "queue_id": queue_id,
        "reviews_sha256": review_digest,
        "new_human_reviews": len(by_source),
        "published_reference_resolutions": len(lookup) if public else 0,
        "teacher_consensus_rows": len(rows) - len(lookup),
        "labels_changed_from_public_reference": changed,
        "used_training_sha256": sha(canonical(rows)),
    }
    return {**save_estimator(manifest, rows, source, output), **source}
