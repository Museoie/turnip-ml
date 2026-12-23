# TFLite fp16 pose model export (`PoseModels/export/`)

Reproducibly converts the Phase 0-validated OpenMMLab ONNX models into
**TFLite fp16** (`float16` weights, `float32` I/O, 100% standard TFLite
builtin ops — no Flex delegate) for shared deployment on iOS (`turnip-ios`)
and Android (`turnip-android`).

## Exported artifacts

| Model key | Output filename | Input (NHWC float32) | Outputs (float32) | Size (fp16) |
|---|---|---|---|---:|
| `rtmdet-nano` | `rtmdet_nano_person_fp16.tflite` | `[1, 320, 320, 3]` (BGR) | `boxes [1, 2100, 4]`, `scores [1, 2100, 1]` | ~2.1 MB |
| `rtmpose-t` | `rtmpose_t_256x192_fp16.tflite` | `[1, 256, 192, 3]` (RGB) | `simcc_x [1, 17, 384]`, `simcc_y [1, 17, 512]` | ~6.7 MB |
| `rtmpose-s` | `rtmpose_s_256x192_fp16.tflite` | `[1, 256, 192, 3]` (RGB) | `simcc_x [1, 17, 384]`, `simcc_y [1, 17, 512]` | ~11.0 MB |

`rtmdet-nano` + `rtmpose-t` together are **~8.85 MB** (smaller than the
previously bundled MoveNet MultiPose Lightning fp16 at 9.59 MB).

### Why `rtmdet-nano` strips the ONNX NMS tail

OpenMMLab's `rtmdet-nano-person` ONNX archive ends with a dynamic
`NonMaxSuppression` + `TopK` subgraph. `export_tflite.py` extracts the
pre-NMS outputs (`boxes [1, 2100, 4]` in `xyxy` input pixels and sigmoid
`scores [1, 2100, 1]`) before converting to TFLite so the exported graph
uses only static-shape TFLite builtin ops (no Flex delegate required on
iOS or Android). The apps apply threshold (`>= 0.3`), standard NMS
(`iou_threshold = 0.6`), and `max_people = 6`, matching `verify_parity.decode_rtmdet_pre_nms`.

### Preprocessing contract (also recorded in `manifest.json`)

- **RTMDet-nano (`[1, 320, 320, 3]`):** top-left letterbox with pad value `114`, **BGR** channel order, `(pixel - [103.53, 116.28, 123.675]) / [57.375, 57.12, 58.395]`.
- **RTMPose-t / RTMPose-s (`[1, 256, 192, 3]`):** box padded by `1.25×` and aspect-fitted to `192/256` (`pose_engines.box_to_center_scale` + `crop_matrix`), **RGB** channel order, `(pixel - [123.675, 116.28, 103.53]) / [58.395, 57.12, 57.375]`. Decode `simcc_x` / `simcc_y` with `argmax / 2.0` (`split_ratio = 2.0`) and `0.5 * (max(simcc_x) + max(simcc_y))`.

## Upstream provenance & licensing

Every upstream archive is fetched and verified against its pinned URL, byte
size, and SHA-256 in [`PoseModels/spike/pose_models.py`](../spike/pose_models.py).

- **Code:** OpenMMLab MMPose / MMDetection (`Apache-2.0`).
- **RTMDet-nano (`coco-obj365-person`):** trained on COCO (`CC-BY-4.0`) + Objects365 (`CC-BY-4.0`).
- **RTMPose-t / RTMPose-s (`body7`):** trained on the OpenMMLab `body7` collection (COCO, AIC, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18) — the exact checkpoints validated by the Phase 0 gate.

## Usage

Keep exported `.tflite` binaries outside this repository checkout (they are
published as GitHub Release assets, never committed).

```sh
python3 -m venv ~/.venvs/pose-export && . ~/.venvs/pose-export/bin/activate
pip install -r PoseModels/export/requirements-export.txt

# Export all three models and run ONNX-vs-TFLite parity verification:
python PoseModels/export/export_tflite.py --out ~/turnip-pose-tflite

# Re-verify an existing export directory against upstream ONNX:
python PoseModels/export/verify_parity.py --out ~/turnip-pose-tflite
```

### Publishing a GitHub Release

```sh
gh release create pose-models-v1 \
  ~/turnip-pose-tflite/rtmdet_nano_person_fp16.tflite \
  ~/turnip-pose-tflite/rtmpose_t_256x192_fp16.tflite \
  ~/turnip-pose-tflite/rtmpose_s_256x192_fp16.tflite \
  ~/turnip-pose-tflite/manifest.json \
  --title "Pose models v1 (RTMDet-nano + RTMPose-t/s TFLite fp16)" \
  --notes "Converted from pinned OpenMMLab ONNX archives via PoseModels/export/export_tflite.py."
```

## Tests

```sh
python -m unittest discover -s PoseModels/export -p 'test_*.py' -v
```

These tests require only `numpy` and run in CI via
`.github/workflows/pose-spike.yml`.
