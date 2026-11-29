from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

import httpx
import numpy as np

from scripts.verify_massive_paired import verify as verify_final
from textlab import chinese, chinese_data, chinese_review, chinese_stats, chinese_study
from textlab.chinese_ledger import study_db
from textlab.dataflow import immutable, read_json


class StatsTests(unittest.TestCase):
    def test_finite_sample_rank_inclusive_ties_and_exact_comparisons(self):
        values = [[p, 1 - p] for p in [0.9, 0.8, 0.65, 0.5]]
        result = chinese_stats.calibrate(values, [0, 0, 0, 0], ".25")
        self.assertEqual((result["rank"], result["threshold"]), (4, 0.5))
        sets = chinese_stats.prediction_sets(
            [[0.6, 0.25, 0.15], [0.5, 0.5, 0], [0.4, 0.35, 0.25]], 0.5
        )
        self.assertEqual(sets.sum(axis=1).tolist(), [1, 2, 0])
        self.assertEqual(chinese_stats.calibrate(values, [0, 0, 0, 0], ".01")["threshold"], 1)
        self.assertEqual(chinese_stats.paired_exact([True] * 4, [False] * 4)["p_two_sided"], 0.125)
        self.assertEqual(chinese_stats.paired_exact([True], [True])["p_two_sided"], 1)
        with self.assertRaises(ValueError):
            chinese_stats.calibrate([[np.nan, 0.1]], [0])


class StudyTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name)
        self.root = self.base / "snapshot"
        self.model = self.base / "model"
        self.registry = self.base / "registry"
        self.labels = ["闹钟", "天气", "音乐"]
        self.key = "offline-only-not-a-real-key"
        spec = {
            "task_id": "offline-study",
            "source": "self-authored",
            "revision": "v1",
            "license": "fixture",
            "labels": self.labels,
            "split_policy": "official",
            "seed": 42,
        }
        rows = [
            {
                "id": f"{part}-{label}-{i}",
                "label": label,
                "text": f"{label}请求{part}{i}",
                "split": part,
            }
            for part, size in (("train", 6), ("calibration", 2), ("test", 2))
            for label in self.labels
            for i in range(size)
        ]
        spec_path = self.base / "task.json"
        immutable(spec_path, spec)
        rows_path = self.base / "rows.jsonl"
        rows_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        self.manifest = chinese_data.prepare(spec_path, rows_path, self.root)
        chinese.fit(self.root, self.model)
        self.seen = []
        self.fail = False

    def sender(self, request):
        body = json.loads(request.content)
        self.assertEqual(str(request.url), "https://api.deepseek.com/chat/completions")
        self.assertEqual(len(body["messages"]), 2)
        self.assertEqual(
            set(body),
            {
                "model",
                "messages",
                "temperature",
                "thinking",
                "response_format",
                "max_tokens",
                "stream",
            },
        )
        self.assertEqual(set(body["messages"][1]), {"role", "content"})
        self.assertEqual(body["messages"][1]["role"], "user")
        text = body["messages"][1]["content"]
        self.assertNotIn("id=", text)
        self.seen.append(text)
        if self.fail:
            raise httpx.ReadTimeout("mock")
        answer = self.labels.index(next(label for label in self.labels if text.startswith(label)))
        return httpx.Response(
            200,
            json={
                "model": "mock-flash",
                "usage": {
                    "prompt_tokens": 90,
                    "completion_tokens": 8,
                    "total_tokens": 98,
                    "prompt_cache_hit_tokens": 0,
                    "prompt_cache_miss_tokens": 90,
                },
                "choices": [
                    {"finish_reason": "stop", "message": {"content": json.dumps({"id": answer})}}
                ],
            },
        )

    def freeze(self, phase="final", **kwargs):
        return chinese_study.freeze(
            self.root,
            phase,
            kwargs.pop("cap", "1"),
            kwargs.pop("concurrency", 2),
            model_dir=self.model,
            **kwargs,
        )

    def run_paid(self, plan):
        return chinese_study.execute(
            plan,
            self.root,
            self.key,
            model_dir=self.model,
            registry=self.registry,
            transport=httpx.MockTransport(self.sender),
        )

    def test_freeze_uses_only_train_calibration_and_rejects_changed_plan(self):
        (self.root / "test.json").unlink()
        plan = self.freeze()
        path = self.base / "plan.json"
        immutable(path, plan)
        self.assertEqual(chinese_study.checked_plan(path, self.root, require_commit=False), plan)
        plan["cap_yuan"] = "2"
        path.write_text(json.dumps(plan))
        with self.assertRaisesRegex(ValueError, "identity"):
            chinese_study.checked_plan(path, self.root, require_commit=False)

    def test_one_shot_cross_plan_cap_no_reissue_and_paired_costs(self):
        plan = self.freeze()
        result = self.run_paid(plan)
        self.assertEqual(result["calls"], 6)
        self.assertIsNone(result["stop_reason"])
        self.assertEqual(self.run_paid(plan)["calls"], 6)
        self.assertEqual(len(self.seen), 6)
        other = self.freeze(cap="2")
        with self.assertRaisesRegex(ValueError, "different frozen plan"):
            self.run_paid(other)
        report = chinese_study.replay(plan, self.root, registry=self.registry)
        self.assertTrue(report["all_usage_confirmed"])
        database = chinese_study.study_directory(plan, self.registry) / "study.sqlite"
        check = verify_final(plan, report, self.root, database)
        self.assertTrue(check["verified"])
        self.assertEqual(check["rows"], 6)
        result = report["results"]
        self.assertEqual(result["methods"]["teacher"]["correct"], 6)
        self.assertEqual(result["methods"]["teacher"]["confirmed_usage"]["total_tokens"], 588)
        self.assertEqual(result["methods"]["cascade"]["dispatched_calls"], result["referred"])
        self.assertEqual(result["methods"]["local"]["confirmed_api_yuan"], "0")
        self.assertEqual(sum(result["set_size_counts"].values()), 6)

    def test_unknown_stops_fresh_dispatch_and_keeps_reserved_budget(self):
        plan = self.freeze(concurrency=8)
        self.fail = True
        outcome = self.run_paid(plan)
        self.assertEqual((outcome["calls"], outcome["unknown_calls"]), (1, 1))
        self.assertGreater(float(outcome["cap_exposure_yuan"]), 0)
        self.fail = False
        self.assertEqual(self.run_paid(plan)["calls"], 1)
        report = chinese_study.replay(plan, self.root, registry=self.registry)
        self.assertEqual(report["results"]["methods"]["teacher"]["missing_predictions"], 6)
        self.assertIsNone(report["results"]["confirmed_cost_ratio_cascade_to_teacher"])

    def test_cap_declined_before_outbound_and_inflight_exclusive_owner(self):
        plan = self.freeze(cap="0.00001")
        result = self.run_paid(plan)
        self.assertEqual(result["calls"], 0)
        self.assertEqual(self.seen, [])
        target = chinese_study.study_directory(plan, self.registry)
        with study_db(target, plan["plan_id"]):
            with self.assertRaisesRegex(ValueError, "another process"):
                self.run_paid(plan)

    def test_existing_reference_resolution_is_distinct_from_new_human_reviews(self):
        plan = self.freeze("train-teacher")
        self.run_paid(plan)
        export = self.base / "teacher.json"
        info = chinese_study.replay(plan, self.root, registry=self.registry, teacher_export=export)
        self.assertEqual(info["usable_labels"], 18)
        teacher = read_json(export)
        teacher["rows"][0]["label"] = None
        teacher["rows"][0]["status"] = "abstained"
        export.write_text(json.dumps(teacher))
        queue = self.base / "queue"
        counts = chinese_review.make_queue(self.root, export, queue, 2)
        self.assertGreaterEqual(counts["disagreements"], 1)
        result = chinese_review.fit_resolved(
            self.root, queue, self.base / "resolved", resolution="published-reference"
        )
        self.assertEqual(result["new_human_reviews"], 0)
        self.assertEqual(result["published_reference_resolutions"], counts["disagreements"])
        self.assertEqual(
            result["teacher_consensus_rows"] + result["published_reference_resolutions"], 18
        )
        with self.assertRaisesRegex(ValueError, "requires independent"):
            chinese_review.fit_resolved(
                self.root, queue, self.base / "human", resolution="new-human"
            )

    def test_pilot_exports_only_one_training_row_per_class(self):
        plan = self.freeze("train-teacher", scope="one-per-label")
        self.run_paid(plan)
        export = self.base / "pilot.json"
        chinese_study.replay(plan, self.root, registry=self.registry, teacher_export=export)
        self.assertEqual(len(read_json(export)["rows"]), 3)
        queue = self.base / "q"
        chinese_review.make_queue(self.root, export, queue, 2)
        with self.assertRaisesRegex(ValueError, "complete teacher queue"):
            chinese_review.fit_resolved(
                self.root, queue, self.base / "m", resolution="published-reference"
            )

    def test_accounting_replay_detects_edited_cost_and_response_identity(self):
        plan = self.freeze()
        self.run_paid(plan)
        folder = chinese_study.study_directory(plan, self.registry)
        for column, value in (("cost", "cost+1"), ("request_sha256", "'changed'")):
            with closing(sqlite3.connect(folder / "study.sqlite")) as conn, conn:
                # Simulate a damaged local ledger in the disposable fixture only.
                key, old = conn.execute(
                    f"SELECT id,{column} FROM calls ORDER BY id LIMIT 1"
                ).fetchone()
                conn.execute(f"UPDATE calls SET {column}={value} WHERE id=?", (key,))
            with self.assertRaises(ValueError):
                chinese_study.replay(plan, self.root, registry=self.registry)
            with closing(sqlite3.connect(folder / "study.sqlite")) as conn, conn:
                conn.execute(f"UPDATE calls SET {column}=? WHERE id=?", (old, key))

    def test_abandoned_reservation_is_unknown_and_never_dispatched(self):
        plan = self.freeze()
        self.run_paid(plan)
        folder = chinese_study.study_directory(plan, self.registry)
        with closing(sqlite3.connect(folder / "study.sqlite")) as conn, conn:
            key = conn.execute("SELECT id FROM calls ORDER BY id LIMIT 1").fetchone()[0]
            conn.execute("DELETE FROM events WHERE sample_id=? AND kind='finish'", (key,))
            conn.execute(
                "UPDATE calls SET status='reserved',answer=NULL,cost=NULL,peak=NULL WHERE id=?",
                (key,),
            )
        outcome = self.run_paid(plan)
        self.assertEqual(outcome["unknown_calls"], 1)
        self.assertEqual(len(self.seen), 6)
        report = chinese_study.replay(plan, self.root, registry=self.registry)
        self.assertTrue(report["ledger_audit"]["verified"])
