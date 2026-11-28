"""Only fresh hand-written Chinese fixtures. No frozen English rows or provider requests."""

from __future__ import annotations

import contextlib
from decimal import Decimal
import io
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from textlab import chinese, chinese_data, chinese_review
from textlab.dataflow import canonical, immutable, read_json, sha


class ChineseTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.root = self.base / "snapshot"
        self.model = self.base / "model"
        self.labels = ["天气", "出行", "音乐"]
        self.spec = {
            "task_id": "smoke",
            "source": "hand-authored",
            "revision": "v1",
            "license": "test fixture",
            "labels": self.labels,
            "split_policy": "official",
            "seed": 42,
        }
        self.task_path = self.base / "task.json"
        immutable(self.task_path, self.spec)
        self.rows = []
        for split, count in (("train", 9), ("calibration", 2), ("test", 2)):
            for index, (label, stem) in enumerate(
                zip(self.labels, ("天气下雨", "搭车出行", "播放音乐"))
            ):
                for i in range(count):
                    key = f"{split}-{index}-{i}"
                    self.rows.append(
                        {"id": key, "text": f"{stem}{key}", "label": label, "split": split}
                    )
        self.path = self.base / "rows.jsonl"

    def write_rows(self):
        self.path.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in self.rows)
        )
        return self.path

    def prepare(self):
        return chinese_data.prepare(self.task_path, self.write_rows(), self.root)

    def test_snapshot_is_order_independent_and_keeps_long_tail(self):
        self.rows = [
            row for row in self.rows if row["split"] != "calibration" or row["label"] == "天气"
        ]
        one = self.prepare()
        self.rows.reverse()
        self.assertEqual(one, self.prepare())
        self.assertEqual(one["partitions"]["calibration"]["missing_labels"], ["出行", "音乐"])
        self.rows[0]["text"] += "修改"
        with self.assertRaisesRegex(ValueError, "immutable"):
            self.prepare()

    def test_conflicting_duplicate_rejected(self):
        row = self.rows[0]
        self.rows.append(
            {**row, "id": "extra", "label": self.labels[1], "text": row["text"].upper()}
        )
        with self.assertRaisesRegex(ValueError, "conflicting labels"):
            self.prepare()

    def test_whole_group_linking_transitively_precedes_dedup(self):
        row = self.rows[0]
        row["group_id"] = "作者A"
        self.rows.append(
            {**row, "id": "duplicate", "group_id": "作者B", "text": row["text"].upper()}
        )
        self.rows[-2]["group_id"] = "作者B"
        with self.assertRaisesRegex(ValueError, "crosses official"):
            self.prepare()
        del self.rows[-2]["group_id"]
        result = self.prepare()
        self.assertEqual(result["duplicates_removed"], 1)

    def test_hash_splits_keep_groups_together_and_reproduce(self):
        task = {**self.spec, "split_policy": "group-hash"}
        rows = {}
        for i, label in itertools.product(range(100), self.labels):
            key = f"g-{i}-{label}"
            for suffix in ("甲", "乙"):
                rows[key + suffix] = {
                    "id": key + suffix,
                    "text": key + suffix,
                    "label": label,
                    "source_group": key,
                    "official_split": None,
                }
        partitions, audit = chinese_data.split_records(task, rows)
        for split, items in partitions.items():
            self.assertEqual(len(items), audit[split]["groups"] * 2)
        self.assertEqual(
            (partitions, audit), chinese_data.split_records(task, dict(reversed(rows.items())))
        )

    def test_training_and_calibration_never_read_test_and_preserve_classifier_order(self):
        self.prepare()
        (self.root / "test.json").unlink()
        before = (self.root / "calibration.json").read_bytes()
        (self.root / "calibration.json").unlink()
        chinese.fit(self.root, self.model)
        (self.root / "calibration.json").write_bytes(before)
        model = chinese.load_model(self.model)
        self.assertEqual(self.labels, model["labels"])
        self.assertFalse(any("calib" in token for token in model["vocabulary"]))
        _, train = chinese_data.open_partition(self.root, "train")
        _, cal = chinese_data.open_partition(self.root, "calibration")
        features, classifier = chinese.train_estimator(train, self.spec["seed"])
        expected = classifier.predict_proba(
            features.transform(chinese_data.normalized(r["text"]) for r in cal)
        )
        result_path = self.base / "cal-probs.json"
        chinese.export_predictions(self.model, result_path, root=self.root)
        result = read_json(result_path)
        order = [list(classifier.classes_).index(label) for label in self.labels]
        np.testing.assert_allclose(
            [r["probabilities"] for r in result["rows"]], expected[:, order], atol=1e-12
        )
        self.assertEqual([r["label"] for r in cal], [r["label"] for r in result["rows"]])
        with self.assertRaisesRegex(ValueError, "only train or calibration"):
            chinese_data.open_partition(self.root, "test")
        (self.root / "calibration.json").write_text("[]")
        with self.assertRaisesRegex(ValueError, "checksum"):
            chinese.export_predictions(self.model, result_path, root=self.root)

    def test_budget_uses_only_verified_metadata_and_decimal_token_prices(self):
        self.prepare()
        for split in chinese_data.SPLITS:
            (self.root / f"{split}.json").unlink()
        report = chinese.budget(self.root, 100, 10, Decimal("1.5"), Decimal("2"), "cny")
        self.assertEqual(report["phases"]["train_teacher_labels"]["calls"], 27)
        self.assertEqual(report["phases"]["test_teacher_predictions"]["calls"], 6)
        self.assertEqual(Decimal(report["total_amount"]), Decimal("0.00561"))
        with self.assertRaisesRegex(ValueError, "finite"):
            chinese.budget(self.root, 100, 10, Decimal("NaN"), Decimal("2"), "cny")

    def test_other_snapshot_with_reused_ids_cannot_supply_calibration_or_teacher_labels(self):
        first = self.prepare()
        chinese.fit(self.root, self.model)
        self.root = self.base / "second-snapshot"
        self.rows[0]["text"] += "更新了数据版本"
        second = self.prepare()
        self.assertNotEqual(first["snapshot_id"], second["snapshot_id"])
        with self.assertRaisesRegex(ValueError, "different model snapshot"):
            chinese.export_predictions(self.model, self.base / "probs.json", root=self.root)
        teacher = self.base / "teacher.json"
        immutable(teacher, {"snapshot_id": first["snapshot_id"]})
        with self.assertRaisesRegex(ValueError, "different training snapshot"):
            chinese_review.make_queue(self.root, teacher, self.base / "queue")

    def test_declared_classes_and_official_splits(self):
        self.rows[0].pop("split")
        with self.assertRaisesRegex(ValueError, "expected official"):
            self.prepare()
        self.rows[0]["split"] = "train"
        self.rows = [row for row in self.rows if row["split"] != "train" or row["label"] != "天气"]
        with self.assertRaisesRegex(ValueError, "train does not cover"):
            self.prepare()

    def test_probability_ties_match_sklearn_class_order_for_unsorted_task_labels(self):
        model = {
            "labels": ["丙", "乙", "丁"],
            "vocabulary": {"天气": 0},
            "idf": [1.0],
            "coef": [[0.0], [0.0], [0.0]],
            "intercept": [0, 0, 0],
        }
        result = chinese.predict_rows(model, [{"id": "unknown", "text": "未知词"}])[0]
        self.assertEqual(result["predicted"], sorted(model["labels"])[0])
        np.testing.assert_allclose(result["probabilities"], [1 / 3] * 3)

    def test_cli_produces_single_top3_and_batch_id_alignment(self):
        self.prepare()
        chinese.fit(self.root, self.model)
        single = ["chinese", "predict", "--model", str(self.model), "--text", "今天会下雨吗"]
        stream = io.StringIO()
        with patch.object(sys, "argv", single), contextlib.redirect_stdout(stream):
            chinese.main()
        answers = json.loads(stream.getvalue())["top3"]
        self.assertEqual({r["label"] for r in answers}, set(self.labels))
        self.assertEqual(answers, sorted(answers, key=lambda r: -r["score"]))
        inputs = self.base / "new.jsonl"
        inputs.write_text('{"id":"一","text":"北京下雨"}\n{"id":"二","text":"切换音乐"}\n')
        path = self.base / "batch.json"
        with (
            patch.object(
                sys,
                "argv",
                [
                    "chinese",
                    "predict",
                    "--model",
                    str(self.model),
                    "--rows",
                    str(inputs),
                    "--out",
                    str(path),
                ],
            ),
            contextlib.redirect_stdout(stream),
        ):
            chinese.main()
        self.assertEqual([r["id"] for r in read_json(path)["rows"]], ["一", "二"])
        inputs.write_text(inputs.read_text() * 2)
        with self.assertRaisesRegex(ValueError, "unique"):
            chinese.read_prediction_input(inputs)

    def test_review_only_disagreements_and_never_treat_machine_consensus_as_gold(self):
        manifest = self.prepare()
        (self.root / "test.json").unlink()
        (self.root / "calibration.json").unlink()
        train = read_json(self.root / "train.json")
        teacher = {
            "snapshot_id": manifest["snapshot_id"],
            "model": "simulated",
            "prompt_sha256": sha(b"simulated"),
            "rows": [{"id": r["id"], "label": r["label"]} for r in train],
        }
        teacher["rows"][0]["label"] = self.labels[1]
        teacher_path = self.base / "teacher.json"
        immutable(teacher_path, teacher)
        queue_dir = self.base / "queue"
        summary = chinese_review.make_queue(self.root, teacher_path, queue_dir, 3)
        queue = read_json(queue_dir / "review.json")
        self.assertEqual(summary["disagreements"], 1)
        self.assertEqual(set(queue["rows"][0]), {"id", "text"})
        self.assertNotIn(queue["rows"][0]["id"], {row["id"] for row in train})
        resolution = {
            "queue_id": queue["queue_id"],
            "rows": [
                {
                    "id": queue["rows"][0]["id"],
                    "label": train[0]["label"],
                    "reason": "阅读原文后的审核",
                }
            ],
        }
        reviewed = self.base / "reviewed.json"
        immutable(reviewed, resolution)
        report = chinese_review.fit_reviewed(self.root, queue_dir, reviewed, self.model)
        self.assertEqual(report["reviewed"], 1)
        self.assertEqual(report["reference_confirmed"], len(train) - 1)
        resolution["rows"].clear()
        reviewed.write_bytes(canonical(resolution))
        with self.assertRaisesRegex(ValueError, "exactly the requested IDs"):
            chinese_review.fit_reviewed(self.root, queue_dir, reviewed, self.model)

        reviewed.write_bytes(canonical({"queue_id": "other", "rows": []}))
        with self.assertRaisesRegex(ValueError, "different queue"):
            chinese_review.fit_reviewed(self.root, queue_dir, reviewed, self.model)
        reviewed.write_bytes(canonical(resolution))
        queue["rows"][0]["text"] = "审核者看到的原文被改动"
        (queue_dir / "review.json").write_bytes(canonical(queue))
        with self.assertRaisesRegex(ValueError, "sheet differs"):
            chinese_review.fit_reviewed(self.root, queue_dir, reviewed, self.model)
