import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from evaluate import evaluate, group_metrics, representative_failures, write_report
from src.detection import PlateBox
from src.pipeline import PlateResult


class EvaluationTests(unittest.TestCase):
    def test_groups_and_diagnosis_with_known_boxes(self):
        image = np.zeros((120, 200, 3), dtype=np.uint8)
        truth = PlateBox(20, 40, 75, 15, 1)
        wrong = PlateBox(100, 75, 30, 10, 0.1)
        found = PlateResult(truth, image, "30F12345", True, 0, [8], 1)
        bad_box = PlateResult(wrong, image, "30F12345", True, 0, [8], 0.1)
        bad_text = PlateResult(truth, image, "30F12346", True, 0, [8], 1)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "labels.jsonl"
            labels = [
                {"image": f"{number}.png", "plate": "30F-123.45", "bbox": truth.as_list(),
                 "lighting": lighting, "source": "synthetic", "split": "test"}
                for number, lighting in enumerate(("day", "night", "day", "night"))
            ]
            labels.append({"split": "train"})
            manifest.write_text("\n".join(map(json.dumps, labels)), encoding="utf-8")
            with patch("evaluate.read_image", return_value=image) as reader, \
                    patch("evaluate.locate_plates", side_effect=[[truth], [wrong, truth], [truth], []]), \
                    patch("evaluate.analyze", side_effect=[[found], [bad_box], [bad_text], []]):
                records = evaluate(manifest, "test", ["hog"])
            self.assertEqual(reader.call_count, 4)

            overall, groups = group_metrics(records)
            row = overall[0]
            self.assertEqual(row["plate_exact"], 0.25)
            self.assertEqual(row["detector_iou_ge_0_5"], 0.5)
            self.assertEqual(row["any_candidate_iou_ge_0_5"], 0.75)
            self.assertEqual(row["ocr_exact_on_matched"], 0.5)
            self.assertEqual(row["character_error_rate"], 0.5312)
            by_lighting = {g["value"]: g for g in groups if g["group"] == "lighting"}
            self.assertEqual(by_lighting["day"]["plate_exact"], 0.5)
            self.assertEqual(by_lighting["night"]["plate_exact"], 0)
            self.assertEqual([r["failure"] for r in representative_failures(records)],
                             ["candidate_not_selected", "wrong_ocr", "no_candidate"])
            write_report(root / "report", "<test>", records, overall, groups)
            html = (root / "report" / "report.html").read_text(encoding="utf-8")
            self.assertIn("&lt;test&gt;", html)
            self.assertNotIn("30F12345", html)
            with (root / "report" / "failures.csv").open(encoding="utf-8-sig") as stream:
                self.assertEqual(len(list(csv.DictReader(stream))), 3)

    def test_empty_report_tables_have_headers(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = root / "labels.jsonl"
            manifest.write_text('{"image":"one.png","plate":"30F12345","bbox":[1,1,4,4],"split":"test"}',
                                encoding="utf-8")
            image = np.zeros((10, 10, 3), dtype=np.uint8)
            truth = PlateBox(1, 1, 4, 4, 1)
            result = PlateResult(truth, image, "30F12345", True, 0, [8], 1)
            with patch("evaluate.read_image", return_value=image), \
                    patch("evaluate.locate_plates", return_value=[truth]), \
                    patch("evaluate.analyze", return_value=[result]):
                records = evaluate(manifest, "test", ["hog"])
            overall, groups = group_metrics(records)
            write_report(root / "report", "test", records, overall, groups)
            for name in ("groups.csv", "failures.csv"):
                self.assertEqual(len((root / "report" / name).read_text(
                    encoding="utf-8-sig").splitlines()), 1)
