"""Build immutable, independent snapshots for a Chinese multiclass experiment."""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path

from textlab.dataflow import canonical, immutable, read_json, sha

SPLITS = ("train", "calibration", "test")


def normalized(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def nonempty(record: dict, key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return value


def validate_task(task: dict) -> None:
    for key in ("task_id", "source", "revision", "license"):
        nonempty(task, key)
    labels = task.get("labels")
    if (
        not isinstance(labels, list)
        or not all(isinstance(label, str) and label.strip() for label in labels)
        or len(set(labels)) != len(labels)
        or len(labels) < 3
    ):
        raise ValueError("labels must contain at least three distinct classes")
    if task.get("split_policy") not in {"official", "group-hash"}:
        raise ValueError("split_policy must be official or group-hash")
    if type(task.get("seed")) is not int:
        raise ValueError("seed must be an integer")


def read_rows(path: Path, task: dict) -> dict[str, dict]:
    result = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                sample_id = nonempty(row, "id")
                text = nonempty(row, "text")
                label = nonempty(row, "label")
                if sample_id in result or label not in task["labels"]:
                    raise ValueError("duplicate ID or unknown label")
                if "group_id" in row:
                    nonempty(row, "group_id")
                if task["split_policy"] == "official":
                    if row.get("split") not in SPLITS:
                        raise ValueError("expected official train/calibration/test split")
                elif "split" in row:
                    raise ValueError("source split supplied with group-hash policy")
                result[sample_id] = {
                    "id": sample_id,
                    "text": text,
                    "label": label,
                    "source_group": row.get("group_id"),
                    "official_split": row.get("split"),
                }
            except ValueError as exc:
                raise ValueError(f"input line {line_number}: {exc}") from exc
    return result


def grouped_rows(rows: dict[str, dict]) -> list[list[dict]]:
    # A source group may be connected to another group by a duplicate utterance.
    # Union both kinds of edges before deleting any duplicate rows.
    parents = {key: key for key in rows}

    def root(key: str) -> str:
        while parents[key] != key:
            parents[key] = parents[parents[key]]
            key = parents[key]
        return key

    seen = {}
    for key, row in rows.items():
        links = [("text", normalized(row["text"]))]
        if row["source_group"] is not None:
            links.append(("source", row["source_group"]))
        for link in links:
            other = seen.setdefault(link, key)
            parents[root(key)] = root(other)
    components = {}
    for key in sorted(rows):
        components.setdefault(root(key), []).append(rows[key])
    return list(components.values())


def split_records(task: dict, rows: dict[str, dict]) -> tuple[dict, dict]:
    partitions = {key: [] for key in SPLITS}
    groups_per_split = Counter()
    for members in grouped_rows(rows):
        group = sha(canonical([row["id"] for row in members]))
        if task["split_policy"] == "official":
            assigned = {row["official_split"] for row in members}
            if len(assigned) != 1:
                raise ValueError(f"group crosses official splits: {group}")
            split = assigned.pop()
        else:
            bucket = int(sha(canonical([task["seed"], group]))[:16], 16) % 100
            split = "train" if bucket < 70 else "calibration" if bucket < 85 else "test"
        groups_per_split[split] += 1
        seen_labels = {}
        for row in members:
            key = normalized(row["text"])
            if key in seen_labels:
                if seen_labels[key] != row["label"]:
                    raise ValueError(f"conflicting labels for normalized text in group {group}")
                continue
            seen_labels[key] = row["label"]
            partitions[split].append(
                {"id": row["id"], "text": row["text"], "label": row["label"], "group": group}
            )

    audit = {}
    for split, items in partitions.items():
        items.sort(key=lambda item: item["id"])
        counts = Counter(item["label"] for item in items)
        missing = [label for label in task["labels"] if label not in counts]
        if not items:
            raise ValueError(f"{split} is empty")
        if split == "train" and missing:
            raise ValueError("train does not cover every declared class")
        audit[split] = {
            "rows": len(items),
            "groups": groups_per_split[split],
            "labels": counts,
            "missing_labels": missing,
        }
    return partitions, audit


def prepare(task_path: Path, rows_path: Path, output: Path) -> dict:
    task = read_json(task_path)
    if not isinstance(task, dict):
        raise ValueError("expected a JSON task object")
    validate_task(task)
    rows = read_rows(rows_path, task)
    partitions, audit = split_records(task, rows)
    details = {
        "format": "chinese-task-v1",
        "task": task,
        "source_rows_sha256": sha(canonical([rows[key] for key in sorted(rows)])),
        "source_rows": len(rows),
        "duplicates_removed": len(rows) - sum(len(items) for items in partitions.values()),
        "partitions": audit,
        "data_sha256": {split: sha(canonical(items)) for split, items in partitions.items()},
    }
    manifest = {"snapshot_id": sha(canonical(details)), **details}
    # Claim output identity before publishing partitions. An interrupted prepare
    # can resume with the same inputs. Other snapshots cannot mix in new files.
    immutable(output / "identity.json", manifest["snapshot_id"])
    for split, items in partitions.items():
        immutable(output / f"{split}.json", items)
    immutable(output / "snapshot.json", manifest)
    return manifest


def open_manifest(root: Path) -> dict:
    manifest = read_json(root / "snapshot.json")
    snapshot_id = manifest["snapshot_id"]
    if (
        manifest["format"] != "chinese-task-v1"
        or read_json(root / "identity.json") != snapshot_id
        or sha(canonical({k: v for k, v in manifest.items() if k != "snapshot_id"})) != snapshot_id
    ):
        raise ValueError("snapshot identity mismatch")
    return manifest


def open_partition(root: Path, split: str) -> tuple[dict, list[dict]]:
    if split not in ("train", "calibration"):
        raise ValueError("this development entry point accepts only train or calibration")
    manifest = open_manifest(root)
    items = read_json(root / f"{split}.json")
    if sha(canonical(items)) != manifest["data_sha256"][split]:
        raise ValueError(f"{split} checksum mismatch")
    return manifest, items
