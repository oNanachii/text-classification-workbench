"""Offline Chinese multiclass task CLI. The public English application is independent."""

from __future__ import annotations

import argparse
import json
import warnings
from decimal import Decimal
from pathlib import Path

import numpy as np
import sklearn
from scipy.special import softmax
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from textlab.chinese_data import nonempty, normalized, open_manifest, open_partition, prepare
from textlab.dataflow import canonical, immutable, read_json, sha

MAX_FEATURES = 24_000
NGRAM_RANGE = (1, 3)


def vectorizer(vocabulary: dict | None = None) -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=NGRAM_RANGE,
        max_features=MAX_FEATURES,
        lowercase=False,
        vocabulary=vocabulary,
    )


def train_estimator(records: list[dict], seed: int) -> tuple[TfidfVectorizer, LogisticRegression]:
    features = vectorizer()
    matrix = features.fit_transform(normalized(row["text"]) for row in records)
    classifier = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        classifier.fit(matrix, [row["label"] for row in records])
    return features, classifier


def save_estimator(
    manifest: dict, records: list[dict], training_source: dict, output: Path
) -> dict:
    labels = manifest["task"]["labels"]
    if {record["label"] for record in records} != set(labels):
        raise ValueError("training labels must cover every declared class")
    features, classifier = train_estimator(records, manifest["task"]["seed"])
    order = [list(classifier.classes_).index(label) for label in labels]
    model = {
        "format": "chinese-char-tfidf-lr-v1",
        "task_id": manifest["task"]["task_id"],
        "snapshot_id": manifest["snapshot_id"],
        "labels": labels,
        "training_source": training_source,
        "settings": {
            "analyzer": "char",
            "ngram_range": list(NGRAM_RANGE),
            "max_features": MAX_FEATURES,
            "solver": "lbfgs",
            "C": 1.0,
            "max_iter": 500,
            "seed": manifest["task"]["seed"],
            "sklearn": sklearn.__version__,
            "numpy": np.__version__,
        },
        "vocabulary": {token: int(index) for token, index in features.vocabulary_.items()},
        "idf": features.idf_.tolist(),
        "coef": classifier.coef_[order].tolist(),
        "intercept": classifier.intercept_[order].tolist(),
    }
    model_id = sha(canonical(model))
    immutable(output / "model.json", {"model_id": model_id, **model})
    return {"model_id": model_id, "snapshot_id": manifest["snapshot_id"], "rows": len(records)}


def fit(root: Path, output: Path) -> dict:
    manifest, records = open_partition(root, "train")
    source = {"type": "source-reference", "training_sha256": manifest["data_sha256"]["train"]}
    return save_estimator(manifest, records, source, output)


def load_model(path: Path) -> dict:
    model = read_json(path / "model.json")
    if (
        model["format"] != "chinese-char-tfidf-lr-v1"
        or sha(canonical({k: v for k, v in model.items() if k != "model_id"})) != model["model_id"]
    ):
        raise ValueError("model identity mismatch")
    return model


def predict_rows(model: dict, rows: list[dict]) -> list[dict]:
    labels = model["labels"]
    # sklearn resolves ties in classes_ order, while the output probability columns
    # follow the task's declared label order.
    class_order = np.argsort(labels)
    features = vectorizer(model["vocabulary"])
    features.idf_ = np.asarray(model["idf"], dtype=float)
    coef = np.asarray(model["coef"], dtype=float)
    intercept = np.asarray(model["intercept"], dtype=float)
    answers = []
    for start in range(0, len(rows), 256):
        batch = rows[start : start + 256]
        matrix = features.transform(normalized(row["text"]) for row in batch)
        probabilities = softmax(matrix @ coef.T + intercept, axis=1)
        answers.extend(
            {
                "id": row["id"],
                "predicted": labels[class_order[np.argmax(probs[class_order])]],
                "probabilities": probs.tolist(),
            }
            for row, probs in zip(batch, probabilities, strict=True)
        )
    return answers


def read_prediction_input(path: Path) -> list[dict]:
    records = []
    ids = set()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("expected one JSON object per line")
            sample_id = nonempty(row, "id")
            if sample_id in ids:
                raise ValueError("prediction IDs must be unique")
            ids.add(sample_id)
            records.append({"id": sample_id, "text": nonempty(row, "text")})
    if not records:
        raise ValueError("prediction input is empty")
    return records


def export_predictions(model_dir: Path, output: Path, *, root=None, rows_path=None) -> dict:
    model = load_model(model_dir)
    if root is not None:
        manifest, rows = open_partition(root, "calibration")
        if manifest["snapshot_id"] != model["snapshot_id"]:
            raise ValueError("calibration data belong to a different model snapshot")
    else:
        rows = read_prediction_input(rows_path)
    predictions = predict_rows(model, rows)
    if root is not None:
        for row, answer in zip(rows, predictions, strict=True):
            answer.update(label=row["label"], group=row["group"])
    result = {
        "model_id": model["model_id"],
        "snapshot_id": model["snapshot_id"],
        "labels": model["labels"],
        "partition": "calibration" if root is not None else "operator-input",
        "rows": predictions,
    }
    immutable(output, result)
    return {"rows": len(rows), "model_id": model["model_id"]}


def budget(
    root: Path,
    input_cap: int,
    output_cap: int,
    input_price: Decimal,
    output_price: Decimal,
    currency: str,
) -> dict:
    if input_cap < 1 or output_cap < 1:
        raise ValueError("each per-request token cap must be positive")
    if not all(rate.is_finite() and rate >= 0 for rate in (input_price, output_price)):
        raise ValueError("prices must be finite non-negative amounts per million tokens")
    if len(currency) != 3 or not currency.isascii() or not currency.isalpha():
        raise ValueError("provide a three-letter currency code")
    manifest = open_manifest(root)
    per_call = (input_cap * input_price + output_cap * output_price) / 1_000_000
    counts = {
        "train_teacher_labels": manifest["partitions"]["train"]["rows"],
        "test_teacher_predictions": manifest["partitions"]["test"]["rows"],
    }
    return {
        "kind": "offline-budget-scenario",
        "snapshot_id": manifest["snapshot_id"],
        "currency": currency.upper(),
        "price_basis": "operator-supplied prices per million tokens",
        "input_cap_verified": False,
        "assumption": (
            "Every fully rendered request including chat overhead must fit the input cap. "
            "This metadata-only estimate does not tokenize prompts or enforce spending."
        ),
        "input_tokens_per_request_cap": input_cap,
        "output_tokens_per_request_cap": output_cap,
        "input_price_per_million": str(input_price),
        "output_price_per_million": str(output_price),
        "phases": {
            phase: {"calls": count, "amount": str(count * per_call)}
            for phase, count in counts.items()
        },
        "total_calls": sum(counts.values()),
        "total_amount": str(sum(counts.values()) * per_call),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="create an immutable grouped snapshot")
    prep.add_argument("--task", type=Path, required=True)
    prep.add_argument("--rows", type=Path, required=True)
    train = commands.add_parser("fit", help="fit the source-reference baseline on train only")
    train.add_argument("--root", type=Path, required=True)
    calibration = commands.add_parser(
        "calibration", help="export labelled calibration probabilities"
    )
    calibration.add_argument("--root", type=Path, required=True)
    predict = commands.add_parser("predict", help="predict operator-supplied JSONL")
    inputs = predict.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--rows", type=Path)
    inputs.add_argument("--text", help="print the three highest-scoring labels for one utterance")
    predict.add_argument("--out", type=Path, help="required for batch --rows")
    estimate = commands.add_parser(
        "budget", help="estimate train and test costs from metadata only"
    )
    estimate.add_argument("--root", type=Path, required=True)
    estimate.add_argument("--input-token-cap", type=int, required=True)
    estimate.add_argument("--output-token-cap", type=int, required=True)
    estimate.add_argument("--input-price-per-million", type=Decimal, required=True)
    estimate.add_argument("--output-price-per-million", type=Decimal, required=True)
    estimate.add_argument("--currency", required=True)
    review = commands.add_parser("review-queue", help="compare imported teacher labels out of fold")
    review.add_argument("--teacher", type=Path, required=True)
    review.add_argument("--folds", type=int, default=3)
    adjudicate = commands.add_parser("fit-reviewed", help="train with the resolved disagreements")
    adjudicate.add_argument("--queue", type=Path, required=True)
    adjudicate.add_argument("--reviews", type=Path, required=True)
    for command_parser in (review, adjudicate):
        command_parser.add_argument("--root", type=Path, required=True)
    for command_parser in (calibration, predict):
        command_parser.add_argument("--model", type=Path, required=True)
    for command_parser in (prep, train, calibration, review, adjudicate):
        command_parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        result = prepare(args.task, args.rows, args.out)
    elif args.command == "budget":
        result = budget(
            args.root,
            args.input_token_cap,
            args.output_token_cap,
            args.input_price_per_million,
            args.output_price_per_million,
            args.currency,
        )
    elif args.command == "fit":
        result = fit(args.root, args.out)
    elif args.command == "review-queue":
        from textlab.chinese_review import make_queue

        result = make_queue(args.root, args.teacher, args.out, args.folds)
    elif args.command == "fit-reviewed":
        from textlab.chinese_review import fit_reviewed

        result = fit_reviewed(args.root, args.queue, args.reviews, args.out)
    elif args.command == "calibration":
        result = export_predictions(args.model, args.out, root=args.root)
    elif args.text is not None:
        if args.out is not None:
            parser.error("single-text prediction prints to the terminal; omit --out")
        model = load_model(args.model)
        sample = {"id": "single", "text": nonempty({"text": args.text}, "text")}
        answer = predict_rows(model, [sample])[0]
        ranking = sorted(
            zip(model["labels"], answer["probabilities"], strict=True),
            key=lambda pair: (-pair[1], pair[0]),
        )
        result = {
            "model_id": model["model_id"],
            "top3": [{"label": label, "score": score} for label, score in ranking[:3]],
        }
    else:
        if args.out is None:
            parser.error("--rows requires an --out path")
        result = export_predictions(args.model, args.out, rows_path=args.rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
