"""Unit tests for the spike's geometry and file formats — no model files.

python -m unittest discover -s PoseModels/spike -p 'test_*.py'
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import itertools
import json
import tempfile
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock

import calibrate_scores
import numpy as np
import pose_engines as pe
import pose_io
import pose_models
import retrack_poses
import run_pose


class InputSizeTests(unittest.TestCase):
    def test_matches_frame_preprocessor(self) -> None:
        # MULTI_PERSON.md: portrait 1080×1920 → 224×384, landscape → 384×224.
        self.assertEqual(pe.movenet_input_size(1080, 1920), (224, 384))
        self.assertEqual(pe.movenet_input_size(1920, 1080), (384, 224))
        self.assertEqual(pe.movenet_input_size(1000, 1000), (384, 384))

    def test_swift_rounding_is_half_away_from_zero(self) -> None:
        self.assertEqual(pe.swift_round(2.5), 3)
        self.assertEqual(pe.swift_round(-2.5), -3)

    def test_stride_mirrors_video_frame_sampler(self) -> None:
        self.assertEqual(pose_io.stride_for(30), 3)
        self.assertEqual(pose_io.stride_for(240), 24)
        self.assertEqual(pose_io.stride_for(0), 3)
        self.assertEqual(pose_io.stride_for(25), 3)  # 2.5 rounds up, as Swift does
        self.assertEqual(pose_io.stride_for(5), 1)


class CropGeometryTests(unittest.TestCase):
    def test_center_scale_fixes_aspect_and_pads(self) -> None:
        center, scale = pe.box_to_center_scale(
            np.array([100, 100, 200, 400]), 192 / 256
        )
        np.testing.assert_allclose(center, [150, 250])
        np.testing.assert_allclose(scale, [375 * 0.75, 375])

    def test_crop_matrix_and_inverse_round_trip(self) -> None:
        center, scale = pe.box_to_center_scale(np.array([50, 80, 170, 380]), 192 / 256)
        m = pe.crop_matrix(center, scale, 192, 256)
        points = np.array([[60.0, 90.0], [150.0, 300.0], [center[0], center[1]]])
        in_input = points @ m[:, :2].T + m[:, 2]
        back = pe.input_to_frame(in_input, center, scale, 192, 256)
        np.testing.assert_allclose(back, points, atol=1e-9)
        np.testing.assert_allclose(in_input[2], [96, 128])

    def test_decode_simcc_peaks(self) -> None:
        sx = np.zeros((1, 17, 384))
        sy = np.zeros((1, 17, 512))
        sx[0, :, 100] = 0.8
        sy[0, :, 300] = 0.6
        locs, vals = pe.decode_simcc(sx, sy)
        np.testing.assert_allclose(locs[0, 0], [50, 150])
        np.testing.assert_allclose(vals[0], 0.7)


class MoveNetParseTests(unittest.TestCase):
    def test_inverts_centered_letterbox(self) -> None:
        # A 1080×1920 portrait frame letterboxed into 224×384. Off-centre and
        # asymmetric points, so a swapped axis or a wrong offset can't cancel out.
        in_w, in_h = 224, 384
        scale = min(in_w / 1080, in_h / 1920)
        ox, oy = (in_w - 1080 * scale) / 2, (in_h - 1920 * scale) / 2

        def to_input(x: float, y: float) -> tuple[float, float]:
            # Frame pixels → padded-input fractions, in MoveNet's (y, x) order.
            return (y * scale + oy) / in_h, (x * scale + ox) / in_w

        row = np.zeros(56)
        row[0], row[1] = to_input(200, 1500)
        row[2] = 0.9
        row[51], row[52] = to_input(100, 300)  # ymin, xmin
        row[53], row[54] = to_input(700, 1800)  # ymax, xmax
        row[55] = 0.5
        values = np.stack([row] + [np.zeros(56)] * 5)
        people = pe.parse_movenet_multipose(values, scale, ox, oy, in_w, in_h)
        self.assertEqual(len(people), 1)  # the five zero rows score below 0.25
        np.testing.assert_allclose(people[0].keypoints[0], [200, 1500, 0.9], atol=1e-6)
        np.testing.assert_allclose(people[0].box, [100, 300, 700, 1800], atol=1e-6)


class NmsTests(unittest.TestCase):
    def test_suppresses_overlap(self) -> None:
        boxes = np.array(
            [[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], dtype=float
        )
        scores = np.array([0.9, 0.8, 0.7])
        self.assertEqual(pe.nms(boxes, scores, 0.5), [0, 2])


class SavedPoseTests(unittest.TestCase):
    def test_primary_is_highest_score_and_empty_is_zeros(self) -> None:
        low = {"score": 0.4, "keypoints": [[0.1, 0.1, 0.5]] * 17}
        high = {"score": 0.9, "keypoints": [[0.7, 0.7, 0.8]] * 17}
        frames = [
            pose_io.PeopleFrame(0, 0.0, [low, high]),
            pose_io.PeopleFrame(3, 0.1, []),
        ]
        saved = pose_io.saved_pose(frames, 1080, 1920)
        self.assertEqual(set(saved), {"width", "height", "frames"})
        self.assertEqual(saved["frames"][0]["keypoints"][0], [0.7, 0.7, 0.8])
        self.assertEqual(saved["frames"][1]["keypoints"], [[0.0, 0.0, 0.0]] * 17)
        self.assertEqual(
            set(saved["frames"][0]), {"frameIndex", "timestamp", "keypoints"}
        )

    def test_people_round_trip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            person = pe.Person(
                box=np.array([108.0, 192.0, 540.0, 960.0]),
                score=0.8,
                keypoints=np.tile([540.0, 960.0, 0.5], (17, 1)),
                detector_score=0.8,
            )
            frames = [
                pose_io.PeopleFrame(0, 0.0, pose_io.normalize([person], 1080, 1920))
            ]
            pose_io.write_engine_outputs(Path(tmp), "a/b.mov", frames, 1080, 1920)
            back, w, h = pose_io.read_people(Path(tmp), "a/b.mov")
            self.assertEqual((w, h), (1080, 1920))
            self.assertEqual(back[0].people[0]["keypoints"][0], [0.5, 0.5, 0.5])
            self.assertEqual(back[0].people[0]["box"], [0.1, 0.1, 0.5, 0.5])
            with gzip.open(Path(tmp) / "people" / "a/b.mov.jsonl.gz", "rt") as f:
                self.assertEqual(
                    json.loads(f.readline()), {"width": 1080, "height": 1920}
                )

    def test_labels_accept_both_trick_shapes(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / "labels.json").write_text(
                json.dumps(
                    {
                        "clips": [
                            {
                                "video": "a.mov",
                                "group": "tripod",
                                "tricks": [[1, 2], {"window": [3, 4], "person": "x"}],
                            },
                            {"video": "b.mov", "group": "gym"},
                        ]
                    }
                )
            )
            clips = pose_io.load_labels(Path(tmp))
            self.assertEqual(clips[0].tricks, [(1.0, 2.0), (3.0, 4.0)])
            self.assertIsNone(clips[1].tricks)


class CalibrationTests(unittest.TestCase):
    def test_isotonic_is_monotone_and_recovers_a_monotone_map(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.uniform(0, 1, 5000)
        y = np.clip(x**2 + rng.normal(0, 0.05, x.size), 0, 1)
        kx, ky = calibrate_scores.fit_isotonic(x, y)
        self.assertLessEqual(len(kx), calibrate_scores.MAX_KNOTS)
        self.assertTrue(all(b >= a for a, b in itertools.pairwise(ky)))
        grid = np.linspace(0.1, 0.9, 9)
        np.testing.assert_allclose(
            calibrate_scores.apply_knots(grid, (kx, ky)), grid**2, atol=0.05
        )

    def test_match_person_picks_nearest_and_rejects_far(self) -> None:
        ref = [[0.5, 0.2 + 0.03 * j, 0.9] for j in range(17)]
        near = {
            "score": 0.5,
            "keypoints": [[0.51, 0.2 + 0.03 * j, 0.4] for j in range(17)],
        }
        far = {
            "score": 0.9,
            "keypoints": [[0.1, 0.2 + 0.03 * j, 0.9] for j in range(17)],
        }
        self.assertIs(calibrate_scores.match_person(ref, [far, near], 1080, 1920), near)
        self.assertIsNone(calibrate_scores.match_person(ref, [far], 1080, 1920))

    def test_refuses_to_write_without_pairs(self) -> None:
        # A reference with no pose for the candidate's video: no pairs, so no
        # calibration — never an identity map passed off as a fitted one.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            candidate, reference = root / "rtmpose-t", root / "ref"
            reference.mkdir()
            _write_eval_dir(candidate, ["a.mov"])
            (reference / "labels.json").write_text(json.dumps({"clips": []}))
            code = calibrate_scores.main(
                ["--reference", str(reference), "--candidate", str(candidate)]
            )
            self.assertEqual(code, 2)
            self.assertFalse((root / "rtmpose-t+cal").exists())

    def test_refuses_out_inside_checkout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = pose_io.REPO_ROOT / "PoseModels" / "spike-out-should-not-exist"
            code = calibrate_scores.main(
                ["--reference", tmp, "--candidate", tmp, "--out", str(out)]
            )
            self.assertEqual(code, 2)
            self.assertFalse(out.exists())


def _write_eval_dir(engine_dir: Path, videos: list[str]) -> None:
    engine_dir.mkdir(parents=True, exist_ok=True)
    clips = [{"video": v, "group": "tripod"} for v in videos]
    (engine_dir / "labels.json").write_text(json.dumps({"clips": clips}))
    person = {"score": 0.9, "box": [0, 0, 1, 1], "keypoints": [[0.5, 0.5, 0.8]] * 17}
    for video in videos:
        frames = [pose_io.PeopleFrame(0, 0.0, [person])]
        pose_io.write_engine_outputs(engine_dir, video, frames, 1080, 1920)


class OutputHygieneTests(unittest.TestCase):
    def test_write_labels_keeps_only_listed_videos(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp) / "src", Path(tmp) / "dst"
            _write_eval_dir(src, ["a.mov", "b.mov", "c.mov"])
            dst.mkdir()
            pose_io.write_labels(src, dst, ["c.mov", "a.mov"])
            self.assertEqual(
                [c.video for c in pose_io.load_labels(dst)], ["a.mov", "c.mov"]
            )

    def test_inside_checkout(self) -> None:
        self.assertTrue(pose_io.inside_checkout(pose_io.REPO_ROOT / "x" / "y"))
        with tempfile.TemporaryDirectory() as tmp:
            self.assertFalse(pose_io.inside_checkout(Path(tmp)))

    def test_engine_outputs_are_byte_reproducible(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            _write_eval_dir(a, ["v.mov"])
            time.sleep(1.1)  # a gzip header carrying mtime would now differ
            _write_eval_dir(b, ["v.mov"])
            for rel in ("people/v.mov.jsonl.gz", "pose/v.mov.json"):
                self.assertEqual((a / rel).read_bytes(), (b / rel).read_bytes(), rel)


class RunPoseValidationTests(unittest.TestCase):
    def _run(self, *extra: str) -> int:
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp) / "eval"
            eval_dir.mkdir()
            (eval_dir / "labels.json").write_text(
                json.dumps({"clips": [{"video": "a.mov", "group": "tripod"}]})
            )
            (eval_dir / "a.mov").write_bytes(b"")
            stderr = io.StringIO()
            with contextlib.redirect_stderr(stderr):
                return run_pose.main(
                    [
                        "--eval-dir",
                        str(eval_dir),
                        "--out",
                        str(Path(tmp) / "out"),
                        *extra,
                    ]
                )

    def test_rejects_unknown_engine_before_running(self) -> None:
        self.assertEqual(self._run("--engines", "movenet,rtmpose-xl"), 2)

    def test_rejects_unknown_video(self) -> None:
        self.assertEqual(self._run("--videos", "nope.mov"), 2)

    def test_rejects_bad_sample_rate(self) -> None:
        self.assertEqual(self._run("--sample-rate", "0"), 2)


class FetchCacheTests(unittest.TestCase):
    def test_cache_is_keyed_by_hash_and_reverified(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "model.zip"
            with zipfile.ZipFile(archive, "w") as z:
                z.writestr("sdk/end2end.onnx", b"onnx-bytes")
            data = archive.read_bytes()
            artifact = pose_models.Artifact(
                "fake",
                archive.as_uri(),
                hashlib.sha256(data).hexdigest(),
                len(data),
                "zip",
            )
            cache = root / "cache"
            with mock.patch.dict(pose_models.ARTIFACTS, {"fake": artifact}):
                onnx = pose_models.fetch("fake", cache)
                self.assertEqual(onnx.read_bytes(), b"onnx-bytes")
                self.assertIn(artifact.sha256[:16], str(onnx))
                # A corrupted cached download is re-fetched, not trusted.
                cached = cache / f"fake-{artifact.sha256[:16]}.zip"
                cached.write_bytes(b"corrupt")
                pose_models.fetch("fake", cache)
                self.assertEqual(cached.read_bytes(), data)
                # No temporary extraction directories left behind.
                self.assertEqual(
                    sorted(p.name for p in cache.iterdir()),
                    sorted([cached.name, f"fake-{artifact.sha256[:16]}"]),
                )
                # Re-pinning the same name to other bytes fails loudly.
                wrong = pose_models.Artifact(
                    "fake", archive.as_uri(), "0" * 64, len(data), "zip"
                )
                with (
                    mock.patch.dict(pose_models.ARTIFACTS, {"fake": wrong}),
                    self.assertRaises(RuntimeError),
                ):
                    pose_models.fetch("fake", cache)


class PersonTrackingTests(unittest.TestCase):
    @staticmethod
    def _person(
        cx: float, cy: float, w: float, h: float, score: float
    ) -> dict[str, object]:
        return {
            "box": [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2],
            "score": score,
            "detectorScore": score,
            "keypoints": [[cx, cy, 0.9]] * 17,
        }

    def test_tracked_primary_does_not_flash_to_bystander_on_score_dip(self) -> None:
        # Active athlete moves across x=0.15..0.35; bystander stands still at x=0.82.
        # On frames 2 and 4 the athlete's score dips below the bystander's — raw
        # primary() would flash to x=0.82 and back, while tracked saved_pose stays
        # locked onto the athlete throughout.
        frames = []
        for i in range(6):
            athlete_x = 0.15 + 0.04 * i
            athlete_score = 0.35 if i in (2, 4) else 0.70
            bystander_score = 0.55
            frames.append(
                pose_io.PeopleFrame(
                    i * 3,
                    i * 0.1,
                    [
                        self._person(athlete_x, 0.5, 0.14, 0.30, athlete_score),
                        self._person(0.82, 0.55, 0.14, 0.30, bystander_score),
                    ],
                )
            )

        untracked = pose_io.saved_pose(frames, 1080, 1920, tracked=False)
        tracked = pose_io.saved_pose(frames, 1080, 1920, tracked=True)
        self.assertGreater(retrack_poses.count_jumps(untracked["frames"]), 0)
        self.assertEqual(retrack_poses.count_jumps(tracked["frames"]), 0)
        for i, fr in enumerate(tracked["frames"]):
            self.assertAlmostEqual(fr["keypoints"][0][0], 0.15 + 0.04 * i, places=5)

    def test_stitches_non_overlapping_tracks_after_long_gap(self) -> None:
        # Athlete visible at t=0..0.3s, absent for 2s (> max_gap=1s), returns at t=2.5..2.8s.
        frames = [
            pose_io.PeopleFrame(0, 0.0, [self._person(0.20, 0.5, 0.15, 0.3, 0.8)]),
            pose_io.PeopleFrame(3, 0.1, [self._person(0.24, 0.5, 0.15, 0.3, 0.8)]),
            pose_io.PeopleFrame(6, 0.2, [self._person(0.28, 0.5, 0.15, 0.3, 0.8)]),
            pose_io.PeopleFrame(30, 1.0, []),
            pose_io.PeopleFrame(75, 2.5, [self._person(0.60, 0.5, 0.15, 0.3, 0.8)]),
            pose_io.PeopleFrame(78, 2.6, [self._person(0.64, 0.5, 0.15, 0.3, 0.8)]),
        ]
        tracks = pose_io.track_people(frames, 1080, 1920)
        self.assertEqual(len(tracks), 2)
        saved = pose_io.saved_pose(frames, 1080, 1920, tracked=True)
        self.assertAlmostEqual(saved["frames"][0]["keypoints"][0][0], 0.20, places=5)
        self.assertEqual(saved["frames"][3]["keypoints"][0], [0.0, 0.0, 0.0])
        self.assertAlmostEqual(saved["frames"][4]["keypoints"][0][0], 0.60, places=5)

    def test_retrack_poses_cli_rewrites_pose_and_enforces_privacy_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            eng = root / "rtmpose-s+cal"
            frames = [
                pose_io.PeopleFrame(
                    i * 3,
                    i * 0.1,
                    [
                        self._person(
                            0.20 + 0.04 * i, 0.5, 0.14, 0.3, 0.35 if i == 2 else 0.75
                        ),
                        self._person(0.85, 0.55, 0.14, 0.3, 0.55),
                    ],
                )
                for i in range(5)
            ]
            pose_io.write_engine_outputs(eng, "clip.mov", frames, 1080, 1920)
            # Overwrite pose/clip.mov.json with untracked flashing version first.
            (eng / "pose" / "clip.mov.json").write_text(
                json.dumps(
                    pose_io.saved_pose(frames, 1080, 1920, tracked=False),
                    sort_keys=True,
                )
            )
            before = json.loads((eng / "pose" / "clip.mov.json").read_text())
            self.assertGreater(retrack_poses.count_jumps(before["frames"]), 0)

            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                code = retrack_poses.main(["--out", str(root)])
            self.assertEqual(code, 0)
            after = json.loads((eng / "pose" / "clip.mov.json").read_text())
            self.assertEqual(retrack_poses.count_jumps(after["frames"]), 0)

        # Refuses --out inside the repository checkout.
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr):
            code = retrack_poses.main(["--out", str(pose_io.REPO_ROOT / "PoseModels")])
        self.assertEqual(code, 2)


if __name__ == "__main__":
    unittest.main()
