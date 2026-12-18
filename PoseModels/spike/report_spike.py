#!/usr/bin/env python3
"""Summarize a spike run: pose coverage in trick windows, detector misses,
latency, and — once the app has scored a directory — its trick score.

    python PoseModels/spike/report_spike.py --out ~/turnip-pose-spike

Writes `<out>/REPORT.md` and prints it. Columns:

- **Usable in tricks**: share of samples inside labelled trick windows whose
  primary pose has >= 6 joints above 0.3 — the escalation ladder's measure
  (`turnip-ios/docs/DESIGN.md`). Only comparable across engines after
  calibration (`calibrate_scores.py`), since it thresholds confidences.
- **Nobody in tricks**: share of trick-window samples where the engine
  found no person at all. For a top-down engine this is the detector
  missing the athlete, the main risk the plan names (inverted bodies).
- **Latency**: this machine's CPU, per sampled frame, and per person for
  the pose stage. Use it to rank candidates; the phone numbers come from
  the converted TFLite models in Phase 1.
- **App score**: `results/<label>.json` totals, after you run
  `TrickDetectionEvaluationTests` on the directory with
  `TEST_RUNNER_TURNIP_EVAL_REUSE_POSE=1`.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import pose_io

# The plan's Phase 0 gate, on numbers this report can compute.
GATE_USABLE_IN_TRICKS = 0.90


def in_any(t: float, windows: list[tuple[float, float]]) -> bool:
    return any(start <= t <= end for start, end in windows)


def summarize(engine_dir: Path) -> dict[str, Any]:
    clips = pose_io.load_labels(engine_dir)
    usable_in: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    nobody_in: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    frames_total = frames_with_person = people_total = 0
    for clip in clips:
        if not (engine_dir / "people" / f"{clip.video}.jsonl.gz").exists():
            continue
        frames, _, _ = pose_io.read_people(engine_dir, clip.video)
        for frame in frames:
            frames_total += 1
            people_total += len(frame.people)
            frames_with_person += bool(frame.people)
            if clip.tricks and in_any(frame.timestamp, clip.tricks):
                for key in (clip.group, "all"):
                    usable_in[key][0] += pose_io.usable(frame.primary())
                    usable_in[key][1] += 1
                    nobody_in[key][0] += not frame.people
                    nobody_in[key][1] += 1

    total_ms: list[float] = []
    per_person_ms: list[float] = []
    crowded_ms: list[float] = []
    timing_path = engine_dir / "timing.json"
    if timing_path.exists():
        for rows in json.loads(timing_path.read_text()).values():
            for row in rows:
                total = row["detect_ms"] + row["pose_ms"]
                total_ms.append(total)
                if row["people"]:
                    per_person_ms.append(row["pose_ms"] / row["people"])
                if row["people"] >= 3:
                    crowded_ms.append(total)

    app_totals = None
    results = engine_dir / "results"
    if results.exists():
        for path in sorted(results.glob("*.json")):
            data = json.loads(path.read_text())
            if data.get("reusedPose"):
                app_totals = {"label": data.get("label"), **data.get("totals", {})}

    return {
        "engine": engine_dir.name,
        "frames": frames_total,
        "with_person": frames_with_person / frames_total
        if frames_total
        else float("nan"),
        "people_per_frame": people_total / frames_total
        if frames_total
        else float("nan"),
        "usable_in_tricks": {k: v[0] / v[1] for k, v in usable_in.items() if v[1]},
        "nobody_in_tricks": {k: v[0] / v[1] for k, v in nobody_in.items() if v[1]},
        "trick_samples": usable_in["all"][1] if "all" in usable_in else 0,
        "ms_p50": pose_io.percentile(total_ms, 50),
        "ms_p95": pose_io.percentile(total_ms, 95),
        "ms_p95_3plus": pose_io.percentile(crowded_ms, 95),
        "ms_per_person_p50": pose_io.percentile(per_person_ms, 50),
        "app_totals": app_totals,
    }


def pct(x: float | None) -> str:
    return "—" if x is None or math.isnan(x) else f"{100 * x:.0f}%"


def ms(x: float) -> str:
    return "—" if math.isnan(x) else f"{x:.1f}"


def render(rows: list[dict[str, Any]]) -> str:
    groups = sorted({g for r in rows for g in r["usable_in_tricks"] if g != "all"})
    head = ["Engine", "Usable in tricks"] + [f"…{g}" for g in groups]
    head += [
        "Nobody in tricks",
        "Frames w/ person",
        "People/frame",
        "ms p50",
        "ms p95",
        "ms p95 (3+ people)",
    ]
    head += ["Pose ms/person", "Gate (usable ≥ 90%)", "App score (saved pose)"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in rows:
        usable_all = r["usable_in_tricks"].get("all")
        calibrated = r["engine"].endswith("+cal") or r["engine"] == "movenet"
        gate = (
            "—"
            if usable_all is None
            else ("pass" if usable_all >= GATE_USABLE_IN_TRICKS else "fail")
        )
        if not calibrated and gate != "—":
            gate += " (uncalibrated)"
        app = "not scored yet"
        if r["app_totals"]:
            app = "; ".join(
                f"{k}: {v}" for k, v in r["app_totals"].items() if k != "label"
            )
        cells = [r["engine"], pct(usable_all)] + [
            pct(r["usable_in_tricks"].get(g)) for g in groups
        ]
        cells += [
            pct(r["nobody_in_tricks"].get("all")),
            pct(r["with_person"]),
            f"{r['people_per_frame']:.2f}",
            ms(r["ms_p50"]),
            ms(r["ms_p95"]),
            ms(r["ms_p95_3plus"]),
            ms(r["ms_per_person_p50"]),
            gate,
            app,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="the run_pose.py --out directory"
    )
    args = parser.parse_args(argv)
    out = args.out.expanduser()
    engine_dirs = sorted(
        p
        for p in out.iterdir()
        if (p / "labels.json").exists() and (p / "people").exists()
    )
    rows = [summarize(d) for d in engine_dirs]
    body = "\n\n".join(
        [
            "# RTMPose spike report",
            render(rows),
            (
                "Gate items this report cannot compute: the app's trick score (run "
                "`TrickDetectionEvaluationTests` with `TEST_RUNNER_TURNIP_EVAL_REUSE_POSE=1` on each "
                "directory; target ≥ MultiPose 384's tripod 13/0/1/1 and the handheld trick caught), the "
                "far-athlete share (≥ 79%), phone latency (Phase 1), and the weights' licence."
            ),
        ]
    )
    (out / "REPORT.md").write_text(body + "\n")
    print(body)
    return 0


if __name__ == "__main__":
    sys.exit(main())
