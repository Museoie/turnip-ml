"""Unit tests for the ONNX -> TFLite fp16 export and parity pipeline.

Numpy-only: no TensorFlow, ONNX Runtime, or downloaded model binaries are
needed, so PR CI runs this suite directly alongside `PoseModels/spike/`.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

_EXPORT_DIR = Path(__file__).resolve().parent
_SPIKE_DIR = _EXPORT_DIR.parent / "spike"
for _d in (_EXPORT_DIR, _SPIKE_DIR):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import export_tflite
import pose_models
import verify_parity


class ExportSpecTests(unittest.TestCase):
    def test_all_specs_reference_pinned_upstream_artifacts(self) -> None:
        filenames: set[str] = set()
        for key, spec in export_tflite.EXPORT_SPECS.items():
            self.assertEqual(key, spec.key)
            self.assertIn(spec.upstream_artifact, pose_models.ARTIFACTS)
            self.assertNotIn(spec.output_filename, filenames)
            filenames.add(spec.output_filename)
            n, c, h, w = spec.input_shape_nchw
            self.assertEqual(spec.input_shape_nhwc, (n, h, w, c))
            self.assertEqual(len(spec.preprocessing["mean"]), 3)
            self.assertEqual(len(spec.preprocessing["std"]), 3)
            # Expected output shapes within a model must be unique so
            # shape-based matching against TFLite PartitionedCall names is exact.
            shapes = [o.shape for o in spec.expected_outputs]
            self.assertEqual(len(shapes), len(set(shapes)))

    def test_parse_model_keys_deduplicates_and_rejects_unknown(self) -> None:
        self.assertEqual(
            export_tflite.parse_model_keys("rtmpose-t, rtmdet-nano, rtmpose-t"),
            ["rtmpose-t", "rtmdet-nano"],
        )
        with self.assertRaises(ValueError):
            export_tflite.parse_model_keys("")
        with self.assertRaises(ValueError):
            export_tflite.parse_model_keys("rtmpose-t,does-not-exist")

    def test_build_manifest_is_deterministic_and_sorted(self) -> None:
        fake_models = {
            "rtmpose-t": {"filename": "b.tflite", "byte_size": 2},
            "rtmdet-nano": {"filename": "a.tflite", "byte_size": 1},
        }
        m1 = export_tflite.build_manifest(fake_models)
        m2 = export_tflite.build_manifest(
            {
                "rtmdet-nano": fake_models["rtmdet-nano"],
                "rtmpose-t": fake_models["rtmpose-t"],
            }
        )
        self.assertEqual(m1["schema_version"], export_tflite.MANIFEST_SCHEMA_VERSION)
        self.assertEqual(list(m1["models"].keys()), ["rtmdet-nano", "rtmpose-t"])
        self.assertEqual(
            json.dumps(m1, indent=2, sort_keys=True),
            json.dumps(m2, indent=2, sort_keys=True),
        )


class ParityHelperTests(unittest.TestCase):
    def test_match_outputs_by_shape_handles_swapped_order(self) -> None:
        expected = {"simcc_x": (1, 17, 384), "simcc_y": (1, 17, 512)}
        arr_x = np.ones((1, 17, 384), dtype=np.float32)
        arr_y = np.full((1, 17, 512), 2.0, dtype=np.float32)
        actual = {"PartitionedCall:0": arr_y, "PartitionedCall:1": arr_x}
        matched = verify_parity.match_outputs_by_shape(expected, actual)
        self.assertIs(matched["simcc_x"], arr_x)
        self.assertIs(matched["simcc_y"], arr_y)

    def test_match_outputs_by_shape_fails_closed(self) -> None:
        with self.assertRaises(ValueError):
            verify_parity.match_outputs_by_shape(
                {"a": (1, 4), "b": (1, 4)},
                {"p0": np.zeros((1, 4)), "p1": np.zeros((1, 4))},
            )
        with self.assertRaises(ValueError):
            verify_parity.match_outputs_by_shape(
                {"simcc_x": (1, 17, 384)},
                {"PartitionedCall:0": np.zeros((1, 8, 384))},
            )

    def test_decode_rtmdet_pre_nms_threshold_nms_and_cap(self) -> None:
        # Exact binary fractions so boundary `score >= 0.5` is exact in IEEE 754.
        boxes = np.array(
            [
                [
                    [0.0, 0.0, 100.0, 100.0],
                    [2.0, 2.0, 100.0, 100.0],
                    [200.0, 0.0, 300.0, 100.0],
                    [0.0, 200.0, 50.0, 250.0],
                ]
            ],
            dtype=np.float32,
        )
        scores = np.array([[[0.75], [0.625], [0.5], [0.25]]], dtype=np.float32)
        kept_boxes, kept_scores = verify_parity.decode_rtmdet_pre_nms(
            boxes, scores, score_threshold=0.5, iou_threshold=0.6, max_people=6
        )
        # Box 1 overlaps box 0 (IoU > 0.9) and is suppressed; box 3 is below 0.5;
        # box 2 sits exactly on the 0.5 threshold and is kept.
        self.assertEqual(kept_boxes.shape, (2, 4))
        np.testing.assert_allclose(kept_scores, [0.75, 0.5])
        np.testing.assert_allclose(kept_boxes[0], [0.0, 0.0, 100.0, 100.0])
        np.testing.assert_allclose(kept_boxes[1], [200.0, 0.0, 300.0, 100.0])

        # max_people=1 keeps only the top-scoring detection.
        capped_boxes, capped_scores = verify_parity.decode_rtmdet_pre_nms(
            boxes, scores, score_threshold=0.5, iou_threshold=0.6, max_people=1
        )
        self.assertEqual(capped_boxes.shape, (1, 4))
        np.testing.assert_allclose(capped_scores, [0.75])

        # Empty when all scores are below threshold.
        empty_boxes, empty_scores = verify_parity.decode_rtmdet_pre_nms(
            boxes, scores, score_threshold=0.875, iou_threshold=0.6, max_people=6
        )
        self.assertEqual(empty_boxes.shape, (0, 4))
        self.assertEqual(empty_scores.shape, (0,))

    def test_compare_simcc_measures_pixel_shift_and_score_diff(self) -> None:
        onnx_x = np.zeros((1, 17, 384), dtype=np.float32)
        onnx_y = np.zeros((1, 17, 512), dtype=np.float32)
        onnx_x[0, :, 100] = 4.0
        onnx_y[0, :, 200] = 6.0

        tf_x = onnx_x.copy()
        tf_y = onnx_y.copy()
        # Shift keypoint 0 by 1 SimCC bin on x (= 0.5 input px with split_ratio=2.0).
        tf_x[0, 0, 100] = 0.0
        tf_x[0, 0, 101] = 3.5

        parity = verify_parity.compare_simcc(
            onnx_x, onnx_y, tf_x, tf_y, split_ratio=2.0
        )
        self.assertAlmostEqual(parity.max_px_err, 0.5, places=6)
        self.assertAlmostEqual(parity.max_score_diff, 0.25, places=6)


class CliGuardTests(unittest.TestCase):
    def test_export_refuses_output_inside_checkout(self) -> None:
        inside = _EXPORT_DIR / ".tmp-should-be-refused"
        rc = export_tflite.main(["--out", str(inside)])
        self.assertEqual(rc, 2)
        self.assertFalse(inside.exists())

    def test_export_refuses_unknown_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            rc = export_tflite.main(["--out", tmp, "--models", "bogus"])
            self.assertEqual(rc, 2)

    def test_verify_parity_refuses_missing_manifest_and_bad_samples(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(verify_parity.main(["--out", tmp]), 2)
            self.assertEqual(verify_parity.main(["--out", tmp, "--samples", "0"]), 2)


if __name__ == "__main__":
    unittest.main()
