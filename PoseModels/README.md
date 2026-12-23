# Pose models

Tooling for the on-device **pose** model: the one that turns video frames
into the 17 COCO keypoints that TKP1, the motion signal and the trick model
read. The trick model itself lives in `Training/`.

## `spike/`: Phase 0 of the RTMPose migration

Decides whether RTMPose (top-down, with an RTMDet-nano person detector) or
RTMO (one-stage) should replace MoveNet MultiPose Lightning. It runs each
candidate on the labelled evaluation footage and writes one evaluation
directory per engine. The apps' existing `TrickDetectionEvaluationTests`
then score those directories, so every candidate gets the same trick score
as MoveNet, from the same detector code.

| Engine | Models |
|---|---|
| `movenet` | MoveNet MultiPose Lightning fp16, long side 384. This is the app's model, and running it here checks the harness. |
| `rtmpose-t`, `rtmpose-s`, `rtmpose-m` | RTMDet-nano (320) + RTMPose body7, 256×192 |
| `rtmpose-m-384` | RTMDet-nano (320) + RTMPose-m body7, 384×288 |
| `rtmo-s` | RTMO-s body7, 640 |

Each artifact is pinned by URL, size and sha256 in
[`pose_models.py`](spike/pose_models.py). If a download's digest doesn't
match, the run stops. The download cache is keyed by that digest, and a
cached file is re-verified before every use.

> **Privacy:** the footage shows real people, and so do the outputs, which
> hold their keypoints. Keep both outside every checkout. `run_pose.py` and
> `calibrate_scores.py` refuse an output directory inside this repository.

Each engine directory's `labels.json` lists only the clips it holds pose
for. `calibrate_scores.py` exits 2 without writing anything when any joint
has no matched (candidate, MoveNet) pairs; usually `--reference` and
`--candidate` cover different videos.

### Steps

```sh
python3 -m venv ~/.venvs/pose-spike && . ~/.venvs/pose-spike/bin/activate
pip install -r PoseModels/spike/requirements.txt
cd PoseModels/spike

# 1. Run the candidates. Footage directory = the apps' turnip-eval directory.
python run_pose.py --eval-dir ~/turnip-eval --out ~/turnip-pose-spike

# 2. Fit each candidate's score calibration against MoveNet. The reference is
#    the pose/ the app saved on its last full evaluation run in ~/turnip-eval.
for e in rtmpose-t rtmpose-s rtmpose-m rtmpose-m-384 rtmo-s; do
  python calibrate_scores.py --reference ~/turnip-eval --candidate ~/turnip-pose-spike/$e
done

# 3. Score every directory with the app's detector (iOS shown; a simulator is
#    enough, because no model runs on saved pose). Android: CONTRIBUTING.md,
#    "Detection evaluation", with TURNIP_EVAL_REUSE_POSE=1.
for d in ~/turnip-pose-spike/*/; do
  e=$(basename "$d")
  TEST_RUNNER_TURNIP_EVAL_DIR="$d" TEST_RUNNER_TURNIP_EVAL_REUSE_POSE=1 \
  TEST_RUNNER_TURNIP_EVAL_LABEL="$e" \
    xcodebuild test -workspace Turnip.xcworkspace -scheme Turnip \
    -destination "id=$UDID" -only-testing:TurnipTests/TrickDetectionEvaluationTests
done

# 4. Summarize: coverage in trick windows, detector misses, latency, app scores.
python report_spike.py --out ~/turnip-pose-spike
```

`pose/<video>.json` selects a temporally tracked primary person
(`pose_io.track_people`, mirroring `PersonTracker.swift`, ranked by motion
activity × box size) instead of raw per-frame `max(score)`, so bystanders
don't cause the skeleton to flash across the frame. To regenerate
`pose/*.json` for an existing run from its saved `people/*.jsonl.gz`
without re-running inference:

```sh
python retrack_poses.py --out ~/turnip-pose-spike
```

### Reading the result

The gate is in the migration plan (Phase 0). A candidate passes when:

- **Trick score** (from step 3): at least as good as MultiPose 384's
  tripod 13 / 0 / 1 / 1, with the handheld trick caught. Score the
  calibrated directory (`<engine>+cal`), because the detector thresholds
  confidences.
- **Usable pose in trick windows**: ≥ 90% after calibration. For the far
  athlete, ≥ 79%. The report can't separate the far athlete, so read that
  from the per-clip strips.
- **Nobody in tricks**: no higher than `movenet`'s. A top-down engine's
  main risk is the detector losing an inverted athlete.
- **Latency**: the report's CPU numbers only rank the candidates. Phone
  numbers come from the converted TFLite models (Phase 1).
- **Calibration transfer**: in `calibration.json`, the
  `leave_one_video_out` threshold agreement should improve on the raw
  numbers for every held-out video. If it doesn't, the map is overfitting
  the footage.

Check the harness first: `movenet` here should score the same as the
app's own last run, within a trick. If it doesn't, the sampling or the
letterbox differs from the app's, and none of the other numbers are
comparable yet.

### Tests

```sh
python -m unittest discover -s PoseModels/spike -p 'test_*.py'
```

These tests need no model files and only numpy
([`requirements-test.txt`](spike/requirements-test.txt)); CI runs them on
every PR touching `PoseModels/` (`.github/workflows/pose-spike.yml`). They
pin the geometry (input size, letterbox, crop affine, SimCC decode) and the
`SavedPose` format to the apps' conventions, plus the CLIs' input checks.
The Swift and Kotlin ports should match the same functions.

## `export/`: Phase 1 TFLite fp16 conversion

Converts the pinned `RTMDet-nano`, `RTMPose-t`, and `RTMPose-s` ONNX archives
into TFLite fp16 (`float16` weights, `float32` I/O, builtin ops only) with
automated ONNX-vs-TFLite parity verification and a deterministic
`manifest.json` for GitHub Release distribution. See
[`export/README.md`](export/README.md) for usage, tensor contracts, and
release commands.
