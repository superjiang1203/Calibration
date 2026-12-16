"""Exercise shared-exposure grouping and resume without a camera or a calibration file."""

from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from python.scripts.marker_calibration import marker_session
from python.scripts.marker_calibration.marker_io import load_config, validate_capture_targets


BATCH = Path(__file__).resolve().parents[1] / "configs/markers/double_cube_33_35_49_54.json"


class MarkerBatchTest(unittest.TestCase):
    def setUp(self):
        cfg = load_config(BATCH, "54,32,23,14")
        self.marker = cfg["marker"]
        self.metadata = dict(capture_group=0, capture_split="train", saved_views=[])
        camera = dict(matrix=np.eye(3), distortion=np.zeros(5))
        self.groups = marker_session.CaptureGroups(self.marker, cfg["calibration"], self.metadata, camera)

    def measure(self, *ids):
        corners = {mid: np.array([[1., 1.], [2., 1.], [2., 2.], [1., 2.]]) for mid in ids}
        with patch.object(self.groups, "board_pose", return_value=np.eye(4)), \
                patch.object(marker_session, "detect", return_value=(corners, [])):
            return self.groups.measure(None, None)

    def test_staggered_faces_and_legacy_resume(self):
        from copy import deepcopy
        saved = deepcopy(self.marker)
        for target in saved["targets"]:
            t, a, b, c, d, e, f, g, h = target["ids"]
            self.assertEqual(target["capture_groups"][1], [a, b, e])
            self.assertEqual(target["capture_groups"][-1], [d, g, h])
            target["capture_groups"] = [[t, a, b, g], [a, b, g], [b, g, h], [t, c, e], [c, d, e], [d, e, f]]
        validate_capture_targets(self.marker, saved)
        self.assertEqual(saved, self.marker)
        self.assertEqual(self.groups.supplemental_plan({9: 5})["targets"][0]["candidates"], [9, 13, 12])

    def test_reference_selection_and_resume(self):
        self.assertEqual(len(set(self.marker["ids"])), 36)
        pair = load_config(BATCH, "23,54")["marker"]
        self.assertEqual(set(pair["ids"]), {54, 53, 52, 51, 50, 49, 35, 34, 33, *range(15, 24)})
        validate_capture_targets(pair, load_config(BATCH, "54,23")["marker"])
        with self.assertRaises(ValueError):
            validate_capture_targets(pair, self.marker)
        for invalid in ("54,54", "49", "54,36", ""):
            with self.assertRaises(ValueError):
                load_config(BATCH, invalid)

    def test_single_faces_are_independent_training_observations(self):
        frame = self.measure(54, 32, 23, 14, 87)
        self.assertEqual(frame["target_references"], [54, 32, 23, 14])
        self.assertEqual(frame["ids"], [14, 23, 32, 54])
        self.assertEqual(self.measure(33)["target_references"], [54])
        with self.assertRaises(ValueError):
            self.measure(87)
        self.metadata["capture_split"] = "test"
        with self.assertRaises(ValueError):
            self.measure(54, 32)
        self.metadata["saved_views"].append(self.measure(54, 34))
        self.assertEqual(self.groups.status()["images"], 0)

    def test_isolated_top_prompts_a_bridge(self):
        side_ids = [53, 52, 51, 50, 49, 35, 34, 33]
        self.metadata["capture_supplement"] = {"disconnected_ids": side_ids}
        target = self.groups.supplemental_plan(dict.fromkeys(side_ids, 1))["targets"][0]
        self.assertEqual(target["bridge_id"], 54)
        self.assertIn(target["id"], [53, 52, 51, 50])
        with self.assertRaises(ValueError):
            load_config(BATCH, "54,39")

    def test_each_rod_must_reach_the_group_minimum(self):
        full = self.measure(54, 53, 32, 31, 23, 22, 14, 13)
        partial = self.measure(54, 53, 32, 31, 23, 22)
        last = self.measure(14, 13)
        self.metadata["saved_views"] = [full] * 9 + [partial]
        self.assertFalse(self.groups.status()["can_advance"])
        self.metadata["saved_views"].append(last)
        self.assertTrue(self.groups.status()["can_advance"])

    def test_supplements_only_use_neighbors_on_the_same_rod(self):
        self.assertEqual(self.groups.supplemental_plan({53: 1})["targets"][0]["candidates"], [53, 33, 49])
        extra = self.groups.supplemental_plan({34: 2, 8: 3})
        self.assertEqual([t["reference_marker_id"] for t in extra["targets"]], [54, 14])
        self.assertNotIn(54, extra["targets"][0]["candidates"])
        self.metadata["capture_extra_groups"] = [extra]
        self.groups.select_group(6)
        frame = self.measure(34, 52, 32, 31, 8, 9)
        self.assertEqual(frame["target_references"], [54, 32, 14])
        self.assertEqual(frame["ids"], [8, 9, 31, 32, 34, 52])
