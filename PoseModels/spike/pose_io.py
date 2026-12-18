"""Video sampling, the evaluation directory's files, and the spike's outputs.

Sampling mirrors `VideoFrameSampler.sampleFrames` on the file path: decode
every frame in display orientation, keep every `stride`th, where
`stride = max(1, round(fps / sample_rate))`, and number frames by their
position in decode order. So a spike frame and an app frame with the same
`frameIndex` are the same picture.

Outputs per engine directory:

- `labels.json` — copied from the evaluation directory, so the directory is
  itself an evaluation directory the apps can score.
- `pose/<video>.json` — the app's `SavedPose` (`TrickDetectionEvaluationTests`):
  the most confident person per frame, frame-normalized. Point
  `TEST_RUNNER_TURNIP_EVAL_DIR` here with `TEST_RUNNER_TURNIP_EVAL_REUSE_POSE=1`.
- `people/<video>.jsonl.gz` — everyone found, per frame (calibration, the
  multi-person tracker, detector-recall checks).
- `timing.json`, `meta.json` — latency and provenance.
"""

from __future__ import annotations

import gzip
import io
import json
import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from pose_engines import N_KEYPOINTS, Person, swift_round

# The turnip-ml checkout. Outputs hold real people's keypoints and must never land in it.
REPO_ROOT = Path(__file__).resolve().parents[2]

USABLE_CONFIDENCE = 0.3  # PoseKeypoint.confidenceThreshold
USABLE_JOINTS = 6  # DESIGN.md escalation ladder: >= 6 joints above 0.3


def stride_for(fps: float, sample_rate: int = 10) -> int:
    """`VideoFrameSampler.stride(forNominalFrameRate:sampleRate:)`."""
    if fps <= 0:
        return max(1, int(swift_round(30.0 / sample_rate)))
    return max(1, int(swift_round(fps / sample_rate)))


@dataclass
class SampledFrame:
    frame_index: int
    timestamp: float
    image: np.ndarray  # BGR, display orientation


def open_video(path: Path) -> tuple[Any, float]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"cannot open {path}")
    # Apply the rotation metadata, as the app's composition applies preferredTransform.
    capture.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
    return capture, float(capture.get(cv2.CAP_PROP_FPS))


def sample_frames(path: Path, sample_rate: int = 10) -> Iterator[SampledFrame]:
    import cv2

    capture, fps = open_video(path)
    stride = stride_for(fps, sample_rate)
    frame_index = 0
    try:
        while True:
            ok = capture.grab()
            if not ok:
                break
            if frame_index % stride == 0:
                ok, image = capture.retrieve()
                if ok:
                    timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                    yield SampledFrame(frame_index, timestamp, image)
            frame_index += 1
    finally:
        capture.release()


# --------------------------------------------------------------------------
# labels.json (EvaluationManifest)
# --------------------------------------------------------------------------


@dataclass
class EvalClip:
    video: str
    group: str
    tricks: list[tuple[float, float]] | None


def inside_checkout(path: Path) -> bool:
    return path.expanduser().resolve().is_relative_to(REPO_ROOT)


def write_labels(source_dir: Path, target_dir: Path, videos: list[str]) -> None:
    """Copy `labels.json` keeping only `videos`, so the target directory names
    exactly the clips it holds pose for: the apps' reuse-pose run would
    otherwise fall through to opening a video that isn't there."""
    manifest = json.loads((source_dir / "labels.json").read_text())
    keep = set(videos)
    manifest["clips"] = [c for c in manifest["clips"] if c["video"] in keep]
    (target_dir / "labels.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )


def load_labels(eval_dir: Path) -> list[EvalClip]:
    manifest = json.loads((eval_dir / "labels.json").read_text())
    clips = []
    for clip in manifest["clips"]:
        tricks = None
        if clip.get("tricks") is not None:
            tricks = []
            for trick in clip["tricks"]:
                window = trick["window"] if isinstance(trick, dict) else trick
                tricks.append((float(window[0]), float(window[1])))
        clips.append(EvalClip(clip["video"], clip["group"], tricks))
    return clips


# --------------------------------------------------------------------------
# Normalized frames
# --------------------------------------------------------------------------


@dataclass
class PeopleFrame:
    frame_index: int
    timestamp: float
    people: list[dict[str, Any]]  # box, score, detectorScore, keypoints — normalized

    def primary(self) -> list[list[float]]:
        """`MultiPoseFrame.primary` as `SavedPose` writes it: the highest-scoring
        person's keypoints, or 17 zero triples when nobody was found."""
        if not self.people:
            return [[0.0, 0.0, 0.0] for _ in range(N_KEYPOINTS)]
        best = max(self.people, key=lambda p: p["score"])
        return [list(map(float, k)) for k in best["keypoints"]]


def normalize(people: list[Person], width: int, height: int) -> list[dict[str, Any]]:
    scale = np.array([width, height])
    out = []
    for person in people:
        kp = person.keypoints.astype(np.float64).copy()
        kp[:, :2] /= scale
        box = person.box.astype(np.float64) / np.tile(scale, 2)
        out.append(
            {
                "box": [round(float(v), 6) for v in box],
                "score": round(float(person.score), 6),
                "detectorScore": None
                if person.detector_score is None
                else round(float(person.detector_score), 6),
                "keypoints": [[round(float(v), 6) for v in row] for row in kp],
            }
        )
    return out


def usable(keypoints: list[list[float]], threshold: float = USABLE_CONFIDENCE) -> bool:
    return sum(1 for k in keypoints if k[2] > threshold) >= USABLE_JOINTS


# --------------------------------------------------------------------------
# Writers / readers
# --------------------------------------------------------------------------


def saved_pose(frames: list[PeopleFrame], width: int, height: int) -> dict[str, Any]:
    return {
        "width": float(width),
        "height": float(height),
        "frames": [
            {
                "frameIndex": f.frame_index,
                "timestamp": f.timestamp,
                "keypoints": f.primary(),
            }
            for f in frames
        ],
    }


def write_engine_outputs(
    engine_dir: Path, video: str, frames: list[PeopleFrame], width: int, height: int
) -> None:
    pose_path = engine_dir / "pose" / f"{video}.json"
    pose_path.parent.mkdir(parents=True, exist_ok=True)
    pose_path.write_text(json.dumps(saved_pose(frames, width, height), sort_keys=True))

    people_path = engine_dir / "people" / f"{video}.jsonl.gz"
    people_path.parent.mkdir(parents=True, exist_ok=True)
    # mtime=0 and sorted keys: re-running on the same input gives the same bytes.
    with (
        gzip.GzipFile(people_path, "wb", mtime=0) as raw,
        io.TextIOWrapper(raw, encoding="utf-8") as out,
    ):
        out.write(json.dumps({"width": width, "height": height}, sort_keys=True) + "\n")
        for f in frames:
            out.write(
                json.dumps(
                    {
                        "frameIndex": f.frame_index,
                        "timestamp": f.timestamp,
                        "people": f.people,
                    },
                    sort_keys=True,
                )
                + "\n"
            )


def read_people(engine_dir: Path, video: str) -> tuple[list[PeopleFrame], int, int]:
    path = engine_dir / "people" / f"{video}.jsonl.gz"
    with gzip.open(path, "rt") as f:
        header = json.loads(f.readline())
        frames = [
            PeopleFrame(row["frameIndex"], row["timestamp"], row["people"])
            for row in map(json.loads, f)
            if row
        ]
    return frames, int(header["width"]), int(header["height"])


def read_saved_pose(eval_dir: Path, video: str) -> dict[str, Any] | None:
    path = eval_dir / "pose" / f"{video}.json"
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text())
    return data


def percentile(values: list[float], q: float) -> float:
    if not values:
        return math.nan
    return float(np.percentile(np.array(values), q))
