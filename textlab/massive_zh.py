"""Convert the pinned MASSIVE zh-CN release into local-only Chinese task inputs."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import tarfile
import tempfile
import unicodedata

from textlab.chinese_data import grouped_rows, normalized
from textlab.dataflow import canonical, immutable, sha

SOURCE = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
ARCHIVE_SHA = "4cba5faa11c71437928e17cb1b9b3d8b8e727e7ea363a3a9a8045e19c0491577"
MEMBERS = {
    "1.1/LICENSE": "c2e6ea015269147de02117ebdd91f30ef09831251f5345fa8365273b1db1d435",
    "1.1/data/zh-CN.jsonl": "992bf0bef3d678f08c27e514739bc851163e8f40f530bfb4d5970a2c24408ace",
}
TASK_ID = "massive-1.1-zh-cn-intent-v1"
SLOT = re.compile(r"\[\s*([a-zA-Z0-9_]+)\s*:\s*[^\[\]]+\]")


def source_lines(archive: Path) -> list[bytes]:
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != ARCHIVE_SHA:
            raise ValueError("archive differs from pinned MASSIVE 1.1 release")
        stream.seek(0)
        with tarfile.open(fileobj=stream, mode="r:gz") as tar:
            for name, expected in MEMBERS.items():
                member = tar.getmember(name)
                if not member.isfile():
                    raise ValueError(f"expected regular file {name}")
                with tar.extractfile(member) as entry:
                    content = entry.read()
                if sha(content) != expected:
                    raise ValueError(f"MASSIVE member checksum mismatch: {name}")
                if name.endswith(".jsonl"):
                    lines = content.splitlines()
        return lines


def template_key(annotation: str) -> str:
    parts = []
    # Structured segments keep slot names distinct from literal utterance text.
    for pos, part in enumerate(SLOT.split(normalized(annotation))):
        if pos % 2:
            parts.append(("slot", part))
        else:
            literal = "".join(
                c for c in part if not c.isspace() and not unicodedata.category(c).startswith("P")
            )
            if literal:
                parts.append(("text", literal))
    return sha(canonical(parts))


def partition_source(lines: list[bytes]) -> tuple[dict, dict, dict]:
    rows = {}
    original, dropped = Counter(), Counter()
    seen_ids, labels = set(), set()
    for line in lines:
        raw = json.loads(line)
        sample_id, official = str(raw["id"]), raw["partition"]
        if raw["locale"] != "zh-CN" or official not in {"train", "dev", "test"}:
            raise ValueError("unexpected locale or source partition")
        if sample_id in seen_ids:
            raise ValueError("duplicate source id")
        seen_ids.add(sample_id)
        original[official] += 1
        if official == "train":
            labels.add(raw["intent"])
        if not raw["utt"].strip() or not raw["annot_utt"].strip():
            dropped["missing_text_or_template"] += 1
            continue
        rows[sample_id] = {
            "id": sample_id,
            "text": raw["utt"],
            "label": raw["intent"],
            "source_group": template_key(raw["annot_utt"]),
            "official_split": official,
        }

    partitions = {key: [] for key in ("train", "development", "calibration", "test")}
    dev_groups = defaultdict(list)
    for group in grouped_rows(rows):
        official = group[0]["official_split"]
        if any(row["official_split"] != official for row in group):
            dropped["group_crosses_official_splits"] += len(group)
            continue
        unique = {}
        conflict = False
        for row in group:  # grouped_rows returns members sorted by source ID.
            previous = unique.setdefault(normalized(row["text"]), row)
            if previous["label"] != row["label"]:
                conflict = True
        if conflict:
            dropped["group_contains_label_conflict"] += len(group)
            continue
        dropped["duplicate_within_group"] += len(group) - len(unique)
        key = sha(canonical([row["id"] for row in group]))
        kept = [
            {k: row[k] for k in ("id", "text", "label")} | {"group_id": key}
            for row in unique.values()
        ]
        if official == "dev":
            order = sha(canonical([TASK_ID, key]))
            dev_groups[kept[0]["label"]].append((order, kept))
        else:
            partitions[official].extend(kept)

    for groups in dev_groups.values():
        for i, (_, members) in enumerate(sorted(groups)):
            partitions["development" if i % 2 else "calibration"].extend(members)
    for records in partitions.values():
        records.sort(key=lambda row: row["id"])

    counts = {key: len(items) for key, items in partitions.items()}
    if sum(original.values()) != sum(dropped.values()) + sum(counts.values()):
        raise ValueError("unaccounted source rows")
    task = {
        "task_id": TASK_ID,
        "source": SOURCE,
        "revision": f"1.1/zh-CN SHA256 {ARCHIVE_SHA}",
        "license": "CC BY 4.0 (Amazon.com Inc. or its affiliates)",
        "labels": sorted(labels),
        "seed": 42,
        "split_policy": "official",
    }
    audit = {
        "task_id": TASK_ID,
        "archive_sha256": ARCHIVE_SHA,
        "member_sha256": MEMBERS,
        "original": dict(sorted(original.items())),
        "removed_rows": dict(sorted(dropped.items())),
        "retained": counts,
        "classes": len(labels),
        "labels_present": {
            key: len({r["label"] for r in items}) for key, items in partitions.items()
        },
        "groups": {key: len({r["group_id"] for r in items}) for key, items in partitions.items()},
    }
    return task, partitions, audit


def write_jsonl(path: Path, rows: list[dict]) -> None:
    data = b"".join(canonical(row) + b"\n" for row in rows)
    with tempfile.NamedTemporaryFile(dir=path.parent) as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
        try:
            os.link(stream.name, path)
        except FileExistsError:
            if path.read_bytes() != data:
                raise ValueError(f"existing file has different content: {path}") from None


def convert(archive: Path, output: Path) -> dict:
    task, partitions, audit = partition_source(source_lines(archive))
    output.mkdir(parents=True, exist_ok=True)
    immutable(output / "task.json", task)
    for key in ("development", "calibration", "test", "train"):
        partitions[key] = [row | {"split": key} for row in partitions[key]]
    write_jsonl(output / "development.jsonl", partitions["development"])
    rows = [row for key in ("train", "calibration", "test") for row in partitions[key]]
    write_jsonl(output / "rows.jsonl", rows)
    immutable(output / "audit.json", audit)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(convert(args.archive, args.out), indent=2))


if __name__ == "__main__":
    main()
