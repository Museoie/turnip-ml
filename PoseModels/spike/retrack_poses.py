#!/usr/bin/env python3
"""Regenerate `pose/<video>.json` from already-saved `people/<video>.jsonl.gz`
using temporally tracked primary-person selection (`pose_io.saved_pose`).

Why: per-frame `max(score)` flashes between the athlete and bystanders in
multi-person gym footage (especially with RTMPose, which detects bystanders
much more reliably than MoveNet). Because `run_pose.py` already saved every
detected person in `people/*.jsonl.gz`, this script rewrites `pose/*.json`
with `PersonTracker` in seconds — no need to re-run pose inference.

    python PoseModels/spike/retrack_poses.py --out ~/turnip-pose-spike
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import pose_io

JUMP_THRESHOLD = 0.18  # torso-centre displacement > 18% of frame in one step


def count_jumps(frames: list[dict[str, Any]]) -> int:
    """Count frame-to-frame torso-centre teleports (a proxy for person flashing)."""
    prev: tuple[float, float] | None = None
    jumps = 0
    for frame in frames:
        kp = frame["keypoints"]
        xs = [kp[k][0] for k in (5, 6, 11, 12) if kp[k][2] > pose_io.USABLE_CONFIDENCE]
        ys = [kp[k][1] for k in (5, 6, 11, 12) if kp[k][2] > pose_io.USABLE_CONFIDENCE]
        cur = (sum(xs) / len(xs), sum(ys) / len(ys)) if xs else None
        if (
            prev is not None
            and cur is not None
            and math.hypot(cur[0] - prev[0], cur[1] - prev[1]) > JUMP_THRESHOLD
        ):
            jumps += 1
        prev = cur
    return jumps


def engine_dirs_under(root: Path, subset: set[str]) -> list[Path]:
    if (root / "people").is_dir():
        return [root] if (not subset or root.name in subset) else []
    dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "people").is_dir())
    if subset:
        dirs = [d for d in dirs if d.name in subset]
    return dirs


def retrack_engine_dir(engine_dir: Path, videos: set[str]) -> tuple[int, int, int]:
    """Rewrite `pose/<video>.json` for every `people/<video>.jsonl.gz` in
    `engine_dir`. Returns `(files_updated, jumps_before, jumps_after)`."""
    people_root = engine_dir / "people"
    files = sorted(people_root.rglob("*.jsonl.gz"))
    updated = 0
    jumps_before = 0
    jumps_after = 0
    for path in files:
        rel = path.relative_to(people_root).as_posix()
        video = rel[: -len(".jsonl.gz")]
        if videos and video not in videos:
            continue
        frames, width, height = pose_io.read_people(engine_dir, video)
        pose_path = engine_dir / "pose" / f"{video}.json"
        if pose_path.exists():
            old = json.loads(pose_path.read_text())
            jumps_before += count_jumps(old.get("frames", []))
        else:
            jumps_before += count_jumps(
                pose_io.saved_pose(frames, width, height, tracked=False)["frames"]
            )
        new_pose = pose_io.saved_pose(frames, width, height, tracked=True)
        jumps_after += count_jumps(new_pose["frames"])
        pose_path.parent.mkdir(parents=True, exist_ok=True)
        pose_path.write_text(json.dumps(new_pose, sort_keys=True))
        updated += 1
    return updated, jumps_before, jumps_after


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="spike output root (containing engine dirs) or a single engine dir",
    )
    parser.add_argument(
        "--engines",
        default="",
        help="comma-separated subset of engine dir names to retrack",
    )
    parser.add_argument(
        "--videos",
        default="",
        help="comma-separated subset of video names to retrack",
    )
    args = parser.parse_args(argv)

    out = args.out.expanduser()
    if pose_io.inside_checkout(out):
        print(
            f"retrack_poses.py: --out {out} is inside the turnip-ml checkout; "
            "pose outputs contain real people and must stay outside the checkout.",
            file=sys.stderr,
        )
        return 2
    if not out.exists():
        print(f"retrack_poses.py: --out {out} does not exist.", file=sys.stderr)
        return 2

    engine_subset = {e for e in args.engines.split(",") if e}
    video_subset = {v for v in args.videos.split(",") if v}
    dirs = engine_dirs_under(out, engine_subset)
    if not dirs:
        print(
            f"retrack_poses.py: no engine directories with people/ found under {out}.",
            file=sys.stderr,
        )
        return 2

    for d in dirs:
        updated, before, after = retrack_engine_dir(d, video_subset)
        print(f"{d.name:18s} {updated:3d} videos retracked: jumps {before} -> {after}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
