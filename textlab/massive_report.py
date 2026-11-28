"""Score only the preregistered MASSIVE zh-CN development subset."""

import argparse
from collections import Counter
import json
from pathlib import Path

from sklearn.metrics import f1_score

from textlab.chinese import load_model, predict_rows
from textlab.dataflow import immutable, sha
from textlab.massive_zh import TASK_ID

# Identities frozen after source preparation and before the first prediction.
DEVELOPMENT_SHA = "08d4d2c79eadf1a75e864d51220732448af7c7cf28a20a7bb944a68e93e546d5"
SNAPSHOT_ID = "36ab06ff53b35dbfc595f06dfdde484c545a3ece46af17707469e83ef539e707"


def score(rows: list[dict], answers: list[dict], labels: list[str]) -> dict:
    target = [r["label"] for r in rows]
    predicted = []
    for row, answer in zip(rows, answers, strict=True):
        if row["id"] != answer["id"] or answer["predicted"] not in labels:
            raise ValueError("prediction does not match the expected sample or label set")
        predicted.append(answer["predicted"])
    pairs = Counter(zip(target, predicted, strict=True))
    correct = sum(count for (a, b), count in pairs.items() if a == b)
    confusions = sorted(
        ((n, a, b) for (a, b), n in pairs.items() if a != b),
        key=lambda item: (-item[0], item[1], item[2]),
    )
    return {
        "rows": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "macro_f1_all_labels": f1_score(
            target, predicted, labels=labels, average="macro", zero_division=0
        ),
        "labels_present": len(set(target)),
        "labels_absent": sorted(set(labels) - set(target)),
        "largest_confusions": [
            {"expected": a, "predicted": b, "count": n} for n, a, b in confusions[:10]
        ],
        "confusion_counts": {
            a: {b: pairs[(a, b)] for b in labels if (a, b) in pairs} for a in labels
        },
    }


def report(data_dir: Path, model_dir: Path) -> dict:
    raw_dev = (data_dir / "development.jsonl").read_bytes()
    if sha(raw_dev) != DEVELOPMENT_SHA:
        raise ValueError("development input differs from the pinned prepared zh-CN subset")
    rows = [json.loads(line) for line in raw_dev.splitlines()]
    model = load_model(model_dir)
    if (
        model["task_id"] != TASK_ID
        or model["snapshot_id"] != SNAPSHOT_ID
        or model["training_source"]["type"] != "source-reference"
    ):
        raise ValueError("expected an upstream-label baseline on the frozen MASSIVE snapshot")
    answers = predict_rows(model, [{"id": r["id"], "text": r["text"]} for r in rows])
    return {
        "task_id": TASK_ID,
        "evaluation_partition": "development",
        "data_sha256": DEVELOPMENT_SHA,
        "model_id": model["model_id"],
        "snapshot_id": model["snapshot_id"],
        "model_settings": model["settings"],
        "training_source": model["training_source"],
        "metrics": score(rows, answers, model["labels"]),
        "paid_calls": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = report(args.source, args.model)
    immutable(args.out, result)
    print(json.dumps({k: v for k, v in result["metrics"].items() if k != "confusion_counts"}))


if __name__ == "__main__":
    main()
