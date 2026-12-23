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
# Multi-person tracking & primary-person selection (mirrors PersonTracker.swift)
# --------------------------------------------------------------------------

TRACK_MIN_OVERLAP = 0.15
TRACK_REACH_BASE = 0.5
TRACK_REACH_PER_SEC = 3.0
TRACK_MAX_GAP_SEC = 1.0


@dataclass
class PersonTrack:
    """One person followed across consecutive frames of a take."""

    track_id: int
    # Frame position (0..len(frames)-1) -> normalized person dict.
    sightings: dict[int, dict[str, Any]]

    @property
    def span(self) -> tuple[int, int]:
        return min(self.sightings), max(self.sightings)


def box_overlap(a: list[float], b: list[float]) -> float:
    """Intersection over union of two normalized [x1, y1, x2, y2] boxes."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def box_distance_in_body_sizes(
    a: list[float], b: list[float], width: int, height: int
) -> float:
    """Distance between box centres in units of the longest box side (pixels)."""
    dx = 0.5 * ((a[0] + a[2]) - (b[0] + b[2])) * width
    dy = 0.5 * ((a[1] + a[3]) - (b[1] + b[3])) * height
    size = max(
        (b[2] - b[0]) * width,
        (b[3] - b[1]) * height,
        (a[2] - a[0]) * width,
        (a[3] - a[1]) * height,
        1e-6,
    )
    return math.hypot(dx, dy) / size


def track_people(
    frames: list[PeopleFrame],
    width: int,
    height: int,
    *,
    min_overlap: float = TRACK_MIN_OVERLAP,
    reach_base: float = TRACK_REACH_BASE,
    reach_per_sec: float = TRACK_REACH_PER_SEC,
    max_gap: float = TRACK_MAX_GAP_SEC,
) -> list[PersonTrack]:
    """Links per-frame detections into tracks, mirroring `PersonTracker.swift`.

    Two-pass greedy matching per frame: box IoU >= `min_overlap` (best first),
    then body-size reach `reach_base + reach_per_sec * dt` (nearest first).
    """
    open_tracks: list[dict[str, Any]] = []
    for pos, frame in enumerate(frames):
        for tr in open_tracks:
            if not tr["closed"] and frame.timestamp - tr["last_seen"] > max_gap + 1e-6:
                tr["closed"] = True
        live = [i for i, tr in enumerate(open_tracks) if not tr["closed"]]
        claimed_people: set[int] = set()
        claimed_tracks: set[int] = set()

        # Pass 1: overlap matches, best first (ties → later person, later track).
        overlap_candidates: list[tuple[float, int, int]] = []
        for p_idx, person in enumerate(frame.people):
            box = person.get("box")
            if box is None:
                continue
            for t_idx in live:
                ov = box_overlap(box, open_tracks[t_idx]["box"])
                if ov >= min_overlap:
                    overlap_candidates.append((ov, p_idx, t_idx))
        overlap_candidates.sort(reverse=True)
        for _, p_idx, t_idx in overlap_candidates:
            if p_idx not in claimed_people and t_idx not in claimed_tracks:
                claimed_people.add(p_idx)
                claimed_tracks.add(t_idx)
                person = frame.people[p_idx]
                tr = open_tracks[t_idx]
                tr["sightings"][pos] = person
                tr["last_seen"] = frame.timestamp
                tr["box"] = person["box"]

        # Pass 2: reach matches for unclaimed people and live tracks, nearest first.
        unclaimed_live = [t_idx for t_idx in live if t_idx not in claimed_tracks]
        reach_candidates: list[tuple[float, int, int]] = []
        for p_idx, person in enumerate(frame.people):
            if p_idx in claimed_people:
                continue
            box = person.get("box")
            if box is None:
                continue
            for t_idx in unclaimed_live:
                dt = max(0.0, frame.timestamp - open_tracks[t_idx]["last_seen"])
                dist = box_distance_in_body_sizes(
                    box, open_tracks[t_idx]["box"], width, height
                )
                if dist <= reach_base + reach_per_sec * dt:
                    reach_candidates.append((dist, p_idx, t_idx))
        reach_candidates.sort()
        for _, p_idx, t_idx in reach_candidates:
            if p_idx not in claimed_people and t_idx not in claimed_tracks:
                claimed_people.add(p_idx)
                claimed_tracks.add(t_idx)
                person = frame.people[p_idx]
                tr = open_tracks[t_idx]
                tr["sightings"][pos] = person
                tr["last_seen"] = frame.timestamp
                tr["box"] = person["box"]

        # Unclaimed detections start new tracks.
        for p_idx, person in enumerate(frame.people):
            if p_idx in claimed_people or person.get("box") is None:
                continue
            open_tracks.append(
                {
                    "id": len(open_tracks),
                    "last_seen": frame.timestamp,
                    "box": person["box"],
                    "closed": False,
                    "sightings": {pos: person},
                }
            )

    return [PersonTrack(tr["id"], tr["sightings"]) for tr in open_tracks]


def _track_score(track: PersonTrack, width: int, height: int) -> float:
    """Rank tracks by motion activity and foreground prominence so an active
    athlete beats a standing bystander, while a large foreground person wins
    when everyone is still."""
    positions = sorted(track.sightings)
    if not positions:
        return 0.0
    areas: list[float] = []
    motion = 0.0
    prev_kp: np.ndarray | None = None
    prev_pos: int | None = None
    for pos in positions:
        person = track.sightings[pos]
        b = person["box"]
        bw = max(0.0, b[2] - b[0])
        bh = max(0.0, b[3] - b[1])
        areas.append(bw * bh)
        kp = np.asarray(person["keypoints"], dtype=np.float64)
        if prev_kp is not None and prev_pos is not None and pos - prev_pos <= 3:
            vis = (kp[:, 2] > USABLE_CONFIDENCE) & (prev_kp[:, 2] > USABLE_CONFIDENCE)
            if int(vis.sum()) >= 4:
                scale = max(bw * width, bh * height, 1e-3)
                dxy = (kp[vis, :2] - prev_kp[vis, :2]) * np.array([width, height])
                step = float(np.mean(np.linalg.norm(dxy, axis=1))) / scale
                motion += min(step, 1.5)
        prev_kp = kp
        prev_pos = pos
    median_area = float(np.median(areas))
    return (motion + 0.25 * len(positions)) * math.sqrt(max(median_area, 1e-4))


def tracked_primary_keypoints(
    frames: list[PeopleFrame], width: int, height: int
) -> list[list[list[float]]]:
    """Select one temporally consistent primary skeleton per frame.

    Links detections with `track_people`, ranks tracks by activity × size, and
    greedily keeps non-overlapping tracks (so an athlete who leaves and
    re-enters keeps both stretches without ever flashing to a bystander).
    """
    empty: list[list[float]] = [[0.0, 0.0, 0.0] for _ in range(N_KEYPOINTS)]
    has_boxes = any("box" in p for f in frames for p in f.people)
    if not has_boxes:
        return [f.primary() for f in frames]

    tracks = track_people(frames, width, height)
    ranked = sorted(
        tracks,
        key=lambda tr: (_track_score(tr, width, height), len(tr.sightings)),
        reverse=True,
    )
    selected: list[PersonTrack] = []
    spans: list[tuple[int, int]] = []
    for tr in ranked:
        s, e = tr.span
        if any(not (e < os or s > oe) for os, oe in spans):
            continue
        selected.append(tr)
        spans.append((s, e))

    by_pos: dict[int, list[list[float]]] = {}
    for tr in selected:
        for pos, person in tr.sightings.items():
            by_pos[pos] = [list(map(float, k)) for k in person["keypoints"]]
    return [
        by_pos.get(pos, [row.copy() for row in empty]) for pos in range(len(frames))
    ]


# --------------------------------------------------------------------------
# Writers / readers
# --------------------------------------------------------------------------


def saved_pose(
    frames: list[PeopleFrame], width: int, height: int, *, tracked: bool = True
) -> dict[str, Any]:
    keypoints_per_frame = (
        tracked_primary_keypoints(frames, width, height)
        if tracked
        else [f.primary() for f in frames]
    )
    return {
        "width": float(width),
        "height": float(height),
        "frames": [
            {
                "frameIndex": f.frame_index,
                "timestamp": f.timestamp,
                "keypoints": kp,
            }
            for f, kp in zip(frames, keypoints_per_frame, strict=True)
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
