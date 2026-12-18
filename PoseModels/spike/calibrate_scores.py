#!/usr/bin/env python3
"""Fit a per-joint score calibration from a candidate engine's confidences to
MoveNet's, and write a calibrated copy of the candidate's evaluation directory.

Why: the app's 0.3 joint threshold, "usable pose" (>= 6 joints above it),
the motion signal and the trick model were all tuned on MoveNet scores.
RTMPose's SimCC peak values are on another scale. A monotone map per joint
keeps the ranking RTMPose gives and puts it on MoveNet's scale, so the
downstream thresholds mean what they meant (migration plan §4, §7.3).

    python PoseModels/spike/calibrate_scores.py \\
        --reference ~/turnip-eval            # MoveNet SavedPose from the app's own run (pose/)
        --candidate ~/turnip-pose-spike/rtmpose-s

`--reference` can also be the spike's own `movenet` directory. The app's run
is the better reference: it is exactly what the app scored.

Writes `<candidate>+cal/` (an evaluation directory, scored like any other)
and `<candidate>+cal/calibration.json`: knots per joint, the pair counts,
and a leave-one-video-out check of how well the map transfers to footage
it wasn't fitted on.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pose_io
from pose_engines import KEYPOINT_NAMES, N_KEYPOINTS

MATCH_MIN_JOINTS = 4
MATCH_MAX_DISTANCE = 0.2  # mean joint distance, in units of the reference pose's extent
MAX_KNOTS = 64


@dataclass
class Pairs:
    """Per joint, (candidate score, reference score) for matched people."""

    by_video: dict[str, list[list[tuple[float, float]]]]

    def pooled(
        self, exclude: set[str] | frozenset[str] = frozenset()
    ) -> list[np.ndarray]:
        joints: list[list[tuple[float, float]]] = [[] for _ in range(N_KEYPOINTS)]
        for video, per_joint in self.by_video.items():
            if video in exclude:
                continue
            for j in range(N_KEYPOINTS):
                joints[j].extend(per_joint[j])
        return [np.array(j, dtype=np.float64).reshape(-1, 2) for j in joints]


def match_person(
    reference: list[list[float]], people: list[dict[str, Any]], width: int, height: int
) -> dict[str, Any] | None:
    ref = np.array(reference, dtype=np.float64)
    visible = ref[:, 2] > pose_io.USABLE_CONFIDENCE
    if visible.sum() < MATCH_MIN_JOINTS or not people:
        return None
    px = ref[visible, :2] * np.array([width, height])
    extent = float(np.linalg.norm(px.max(axis=0) - px.min(axis=0)))
    if extent <= 1e-6:
        return None
    best, best_distance = None, np.inf
    for person in people:
        cand = np.array(person["keypoints"], dtype=np.float64)[visible, :2] * np.array(
            [width, height]
        )
        distance = float(np.mean(np.linalg.norm(cand - px, axis=1))) / extent
        if distance < best_distance:
            best, best_distance = person, distance
    return best if best_distance <= MATCH_MAX_DISTANCE else None


def collect_pairs(
    reference_dir: Path, candidate_dir: Path, videos: list[str], sample_rate: int
) -> Pairs:
    by_video: dict[str, list[list[tuple[float, float]]]] = {}
    for video in videos:
        saved = pose_io.read_saved_pose(reference_dir, video)
        if saved is None:
            print(f"skip {video}: no reference pose", file=sys.stderr)
            continue
        if not (candidate_dir / "people" / f"{video}.jsonl.gz").exists():
            print(f"skip {video}: no candidate output", file=sys.stderr)
            continue
        frames, width, height = pose_io.read_people(candidate_dir, video)
        by_index = {f.frame_index: f for f in frames}
        by_time = sorted(frames, key=lambda f: f.timestamp)
        times = np.array([f.timestamp for f in by_time])
        per_joint: list[list[tuple[float, float]]] = [[] for _ in range(N_KEYPOINTS)]
        for ref_frame in saved["frames"]:
            cand = by_index.get(ref_frame["frameIndex"])
            if cand is None and len(times):
                # A different stride (the app read another fps): nearest sample in time.
                i = int(np.argmin(np.abs(times - ref_frame["timestamp"])))
                if abs(times[i] - ref_frame["timestamp"]) <= 0.5 / sample_rate:
                    cand = by_time[i]
            if cand is None:
                continue
            person = match_person(ref_frame["keypoints"], cand.people, width, height)
            if person is None:
                continue
            for j in range(N_KEYPOINTS):
                per_joint[j].append(
                    (
                        float(person["keypoints"][j][2]),
                        float(ref_frame["keypoints"][j][2]),
                    )
                )
        by_video[video] = per_joint
    return Pairs(by_video)


def fit_isotonic(
    x: np.ndarray, y: np.ndarray, max_knots: int = MAX_KNOTS
) -> tuple[list[float], list[float]]:
    """Monotone non-decreasing piecewise-linear map x → y, as at most
    `max_knots` knots: quantile-bin x, then pool-adjacent-violators over the
    bin means weighted by bin counts."""
    if len(x) == 0:
        return [0.0, 1.0], [0.0, 1.0]
    order = np.argsort(x)
    x, y = x[order], y[order]
    edges = np.unique(np.quantile(x, np.linspace(0, 1, max_knots + 1)))
    bins = np.clip(
        np.searchsorted(edges, x, side="right") - 1, 0, max(len(edges) - 2, 0)
    )
    xs, ys, ws = [], [], []
    for b in np.unique(bins):
        mask = bins == b
        xs.append(float(x[mask].mean()))
        ys.append(float(y[mask].mean()))
        ws.append(float(mask.sum()))
    # Pool adjacent violators.
    blocks: list[list[float]] = []  # [x_sum_weighted, y_mean, weight]
    for xi, yi, wi in zip(xs, ys, ws, strict=True):
        blocks.append([xi * wi, yi, wi])
        while len(blocks) > 1 and blocks[-2][1] > blocks[-1][1]:
            x2, y2, w2 = blocks.pop()
            x1, y1, w1 = blocks.pop()
            blocks.append([x1 + x2, (y1 * w1 + y2 * w2) / (w1 + w2), w1 + w2])
    knots_x = [b[0] / b[2] for b in blocks]
    knots_y = [float(np.clip(b[1], 0.0, 1.0)) for b in blocks]
    return knots_x, knots_y


def apply_knots(
    scores: np.ndarray, knots: tuple[list[float], list[float]]
) -> np.ndarray:
    kx, ky = knots
    if len(kx) == 1:
        return np.full_like(scores, ky[0], dtype=np.float64)
    return np.interp(scores, kx, ky)


def fit(pairs: Pairs, exclude: set[str]) -> list[tuple[list[float], list[float]]]:
    return [fit_isotonic(p[:, 0], p[:, 1]) for p in pairs.pooled(exclude)]


def leave_one_out(pairs: Pairs) -> dict[str, Any]:
    """Per held-out video: mean |score − MoveNet| raw and calibrated, and how
    often the >0.3 decision agrees with MoveNet's, raw and calibrated."""
    report: dict[str, Any] = {}
    for video in pairs.by_video:
        knots = fit(pairs, exclude={video})
        held = pairs.pooled(exclude=set(pairs.by_video) - {video})
        raw_err, cal_err, raw_agree, cal_agree, n = 0.0, 0.0, 0.0, 0.0, 0
        for j in range(N_KEYPOINTS):
            if len(held[j]) == 0:
                continue
            cand, ref = held[j][:, 0], held[j][:, 1]
            cal = apply_knots(cand, knots[j])
            t = pose_io.USABLE_CONFIDENCE
            raw_err += float(np.abs(cand - ref).sum())
            cal_err += float(np.abs(cal - ref).sum())
            raw_agree += float(((cand > t) == (ref > t)).sum())
            cal_agree += float(((cal > t) == (ref > t)).sum())
            n += len(cand)
        if n:
            report[video] = {
                "pairs": n,
                "mae_raw": round(raw_err / n, 4),
                "mae_calibrated": round(cal_err / n, 4),
                "threshold_agreement_raw": round(raw_agree / n, 4),
                "threshold_agreement_calibrated": round(cal_agree / n, 4),
            }
    return report


def write_calibrated(
    candidate_dir: Path, out_dir: Path, videos: list[str], knots: list[Any]
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    present = [
        v for v in videos if (candidate_dir / "people" / f"{v}.jsonl.gz").exists()
    ]
    pose_io.write_labels(candidate_dir, out_dir, present)
    for name in ("timing.json", "meta.json"):
        if (candidate_dir / name).exists():
            shutil.copyfile(candidate_dir / name, out_dir / name)
    for video in present:
        frames, width, height = pose_io.read_people(candidate_dir, video)
        for frame in frames:
            for person in frame.people:
                kp = np.array(person["keypoints"], dtype=np.float64)
                for j in range(N_KEYPOINTS):
                    kp[j, 2] = float(apply_knots(np.array([kp[j, 2]]), knots[j])[0])
                person["keypoints"] = [[round(float(v), 6) for v in row] for row in kp]
        pose_io.write_engine_outputs(out_dir, video, frames, width, height)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="evaluation dir with MoveNet pose/<video>.json",
    )
    parser.add_argument(
        "--candidate", type=Path, required=True, help="a run_pose.py engine directory"
    )
    parser.add_argument("--out", type=Path, help="default: <candidate>+cal")
    parser.add_argument(
        "--exclude-from-fit",
        default="",
        help="comma-separated videos held out of the fit",
    )
    parser.add_argument("--sample-rate", type=int, default=10)
    args = parser.parse_args(argv)

    reference, candidate = args.reference.expanduser(), args.candidate.expanduser()
    out = (args.out or candidate.with_name(candidate.name + "+cal")).expanduser()
    if pose_io.inside_checkout(out):
        print(
            f"error: --out {out} is inside the repository; outputs contain real "
            "people and must stay outside the checkout",
            file=sys.stderr,
        )
        return 2
    videos = [c.video for c in pose_io.load_labels(candidate)]
    pairs = collect_pairs(reference, candidate, videos, args.sample_rate)
    exclude = {v for v in args.exclude_from_fit.split(",") if v}
    pooled = pairs.pooled(exclude)
    empty = [name for name, p in zip(KEYPOINT_NAMES, pooled, strict=True) if not len(p)]
    if empty:
        print(
            "error: no matched (candidate, reference) pairs for "
            f"{', '.join(empty)}; check --reference and --candidate point at "
            "runs over the same videos",
            file=sys.stderr,
        )
        return 2
    knots = fit(pairs, exclude)
    loo = leave_one_out(pairs)

    write_calibrated(candidate, out, videos, knots)
    (out / "calibration.json").write_text(
        json.dumps(
            {
                "candidate": candidate.name,
                "reference": str(reference),
                "excluded_from_fit": sorted(exclude),
                "joints": {
                    name: {
                        "x": [round(v, 5) for v in kx],
                        "y": [round(v, 5) for v in ky],
                        "pairs": len(pooled[j]),
                    }
                    for j, (name, (kx, ky)) in enumerate(
                        zip(KEYPOINT_NAMES, knots, strict=True)
                    )
                },
                "leave_one_video_out": loo,
            },
            indent=2,
            sort_keys=True,
        )
    )
    print(f"wrote {out} ({sum(len(p) for p in pooled)} joint pairs)")
    for video, row in loo.items():
        print(
            f"  held out {video}: MAE {row['mae_raw']} → {row['mae_calibrated']}, "
            f">0.3 agreement {row['threshold_agreement_raw']} → {row['threshold_agreement_calibrated']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
