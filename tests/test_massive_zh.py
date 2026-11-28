import json
from pathlib import Path
import tempfile
import unittest

from textlab.massive_report import report, score
from textlab.massive_zh import partition_source, template_key, write_jsonl


def source(i, text, annotation, label, split):
    return json.dumps(
        {
            "id": i,
            "locale": "zh-CN",
            "utt": text,
            "annot_utt": annotation,
            "intent": label,
            "partition": split,
        }
    ).encode()


class MassivePreparationTests(unittest.TestCase):
    def test_quarantine_transitive_cross_split_and_conflicting_gold(self):
        lines = [
            source("a", "早上九点叫我", "早上 [time : 九点] 叫我", "alarm", "train"),
            source("b", "早上八点叫我", "早上 [time : 八点] 叫我", "alarm", "train"),
            source("c", "早上八点叫我", "早上八点叫我", "alarm", "dev"),
            source("d", "关闭", "关闭", "cancel", "test"),
            source("e", "关闭", "关闭", "pause", "test"),
            source("f", "播放音乐", "播放音乐", "play", "train"),
            source("g", "播放音乐", "播放音乐", "play", "train"),
        ]
        _, parts, audit = partition_source(lines)
        self.assertEqual([r["id"] for r in parts["train"]], ["f"])
        self.assertEqual(
            audit["removed_rows"],
            {
                "duplicate_within_group": 1,
                "group_contains_label_conflict": 2,
                "group_crosses_official_splits": 3,
            },
        )
        self.assertEqual(partition_source(lines), partition_source(list(reversed(lines))))

    def test_slot_value_is_ignored_but_slot_type_and_literal_are_distinct(self):
        self.assertEqual(template_key("听 [song : 甲]！"), template_key("听[song:乙]"))
        self.assertNotEqual(template_key("听[song:甲]"), template_key("听[artist:甲]"))
        self.assertNotEqual(template_key("听[song:甲]"), template_key("听song"))

    def test_scoring_macro_includes_absent_labels_and_refuses_unpinned_input(self):
        rows = [{"id": "1", "label": "a"}, {"id": "2", "label": "b"}]
        answers = [{"id": "1", "predicted": "a"}, {"id": "2", "predicted": "a"}]
        scores = score(rows, answers, ["a", "b", "c"])
        self.assertEqual(scores["accuracy"], 0.5)
        self.assertAlmostEqual(scores["macro_f1_all_labels"], 2 / 9)
        self.assertEqual(scores["labels_absent"], ["c"])
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            write_jsonl(folder / "development.jsonl", rows)
            with self.assertRaisesRegex(ValueError, "differs"):
                report(folder, folder)
            with self.assertRaisesRegex(ValueError, "different content"):
                write_jsonl(folder / "development.jsonl", answers)
