#!/usr/bin/env python3
"""Phase 0 of the RTMPose migration plan: run each candidate pose engine on
the labelled evaluation footage and write one evaluation directory per
engine that the apps' `TrickDetectionEvaluationTests` can score.

    python PoseModels/spike/run_pose.py --eval-dir ~/turnip-eval --out ~/turnip-pose-spike

Then, per engine (iOS; the simulator is enough, no model runs):

    TEST_RUNNER_TURNIP_EVAL_DIR=~/turnip-pose-spike/rtmpose-s \\
    TEST_RUNNER_TURNIP_EVAL_REUSE_POSE=1 TEST_RUNNER_TURNIP_EVAL_LABEL=rtmpose-s \\
      xcodebuild test -workspace Turnip.xcworkspace -scheme Turnip \\
      -destination "id=$UDID" -only-testing:TurnipTests/TrickDetectionEvaluationTests

The footage shows real people: it never enters this repository, and neither
do the outputs (they hold the same people's keypoints). Keep `--out`
outside any checkout.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import pose_io
import pose_models
from pose_engines import ENGINE_NAMES, Timing, build_engine

DEFAULT_CACHE = Path.home() / ".cache" / "turnip-pose-spike"


def run_engine(
    name: str, args: argparse.Namespace, clips: list[pose_io.EvalClip]
) -> None:
    engine = build_engine(
        name,
        args.cache,
        threads=args.threads,
        detector_threshold=args.detector_threshold,
    )
    engine_dir: Path = args.out / name
    engine_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.eval_dir / "labels.json", engine_dir / "labels.json")

    timings: dict[str, list[dict[str, float]]] = {}
    for clip in clips:
        frames: list[pose_io.PeopleFrame] = []
        per_frame: list[Timing] = []
        width = height = 0
        started = time.perf_counter()
        for sample in pose_io.sample_frames(
            args.eval_dir / clip.video, args.sample_rate
        ):
            height, width = sample.image.shape[:2]
            people, timing = engine(sample.image)
            per_frame.append(timing)
            frames.append(
                pose_io.PeopleFrame(
                    sample.frame_index,
                    sample.timestamp,
                    pose_io.normalize(people, width, height),
                )
            )
        pose_io.write_engine_outputs(engine_dir, clip.video, frames, width, height)
        timings[clip.video] = [
            {"detect_ms": t.detect_ms, "pose_ms": t.pose_ms, "people": t.people}
            for t in per_frame
        ]
        total = [t.total_ms for t in per_frame]
        print(
            f"{name:14s} {clip.video}: {len(frames)} frames in {time.perf_counter() - started:.1f}s, "
            f"p50 {pose_io.percentile(total, 50):.1f} ms, p95 {pose_io.percentile(total, 95):.1f} ms/frame",
            flush=True,
        )

    (engine_dir / "timing.json").write_text(json.dumps(timings))
    (engine_dir / "meta.json").write_text(
        json.dumps(
            {
                "engine": name,
                "artifacts": {
                    a: {
                        "url": pose_models.ARTIFACTS[a].url,
                        "sha256": pose_models.ARTIFACTS[a].sha256,
                    }
                    for a in engine.artifacts
                },
                "sample_rate": args.sample_rate,
                "detector_threshold": args.detector_threshold,
                "threads": args.threads,
                "note": "Latency is this machine's CPU through ONNX Runtime / LiteRT, not a phone's.",
            },
            indent=2,
        )
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--eval-dir",
        type=Path,
        required=True,
        help="directory with labels.json and the videos",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="where per-engine evaluation directories go",
    )
    parser.add_argument(
        "--engines",
        default=",".join(ENGINE_NAMES),
        help=f"comma-separated subset of: {', '.join(ENGINE_NAMES)}",
    )
    parser.add_argument(
        "--videos", default="", help="comma-separated subset of labels.json videos"
    )
    parser.add_argument(
        "--cache", type=Path, default=DEFAULT_CACHE, help="model download cache"
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=10,
        help="samples per second of footage (app default 10)",
    )
    parser.add_argument(
        "--threads", type=int, default=0, help="inference threads (0 = runtime default)"
    )
    parser.add_argument(
        "--detector-threshold",
        type=float,
        default=0.3,
        help="minimum person score from RTMDet / RTMO (MoveNet keeps the app's 0.25)",
    )
    args = parser.parse_args(argv)

    args.eval_dir = args.eval_dir.expanduser()
    args.out = args.out.expanduser()
    args.cache = args.cache.expanduser()
    if args.out.resolve().is_relative_to(Path(__file__).resolve().parents[2]):
        print(
            "--out is inside the turnip-ml checkout; the outputs hold real people's pose. Refusing.",
            file=sys.stderr,
        )
        return 2

    clips = pose_io.load_labels(args.eval_dir)
    if args.videos:
        wanted = set(args.videos.split(","))
        clips = [c for c in clips if c.video in wanted]
    for name in [e for e in args.engines.split(",") if e]:
        run_engine(name, args, clips)
    return 0


if __name__ == "__main__":
    sys.exit(main())
