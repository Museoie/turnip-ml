#!/usr/bin/env python3
"""Verify ONNX vs. TFLite fp16 numerical parity for exported pose models.

CLI contract
------------
Inputs:
  --out DIR          Export directory containing `manifest.json` and `.tflite`
                     files produced by `export_tflite.py`.
  --cache DIR        Content-addressed upstream download cache (default:
                     `~/.cache/turnip-pose-models`).
  --samples N        Number of seeded synthetic inputs per model (default: 4).
  --seed INT         PRNG seed for synthetic inputs (default: 20261223).

Fail-closed & exit codes:
  0  Every `.tflite` matches `manifest.json` (byte size + SHA-256) and passes
     numerical parity against the pinned upstream ONNX model.
  2  Missing/corrupt manifest, digest mismatch, shape mismatch, or parity
     threshold exceeded. Errors are printed to stderr as
     `verify_parity: error: <msg>`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

_SPIKE_DIR = Path(__file__).resolve().parent.parent / "spike"
if str(_SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(_SPIKE_DIR))

import export_tflite
import pose_engines
import pose_models

# Parity tolerances for float16 weights vs. float32 ONNX reference.
SIMCC_MAX_MEAN_ABS_DIFF = 0.02
SIMCC_MAX_ABS_DIFF = 0.10
SIMCC_MIN_COSINE_SIM = 0.995
SIMCC_CONFIDENT_SCORE = 0.5
SIMCC_MAX_KEYPOINT_PX_ERR = 1.0
RTMDET_MAX_SCORE_MEAN_DIFF = 0.01
RTMDET_MAX_BOX_MEAN_DIFF = 0.5


@dataclass(frozen=True)
class SimCCParity:
    max_abs_x: float
    mean_abs_x: float
    max_abs_y: float
    mean_abs_y: float
    cosine_sim_x: float
    cosine_sim_y: float
    max_px_err: float
    mean_px_err: float
    confident_max_px_err: float | None
    max_score_diff: float


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.reshape(-1).astype(np.float64)
    fb = b.reshape(-1).astype(np.float64)
    denom = float(np.linalg.norm(fa) * np.linalg.norm(fb))
    if denom == 0.0:
        return 1.0 if np.allclose(fa, fb) else 0.0
    return float(np.dot(fa, fb) / denom)


def match_outputs_by_shape(
    expected_shapes: Mapping[str, tuple[int, ...]],
    actual_outputs: Mapping[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Maps `actual_outputs` (e.g. TFLite `PartitionedCall:*`) onto semantic
    names by exact tensor shape. Fails closed on missing or ambiguous shapes."""
    if len(set(expected_shapes.values())) != len(expected_shapes):
        raise ValueError("expected_shapes contains duplicate shapes")
    by_shape: dict[tuple[int, ...], list[str]] = {}
    for name, arr in actual_outputs.items():
        by_shape.setdefault(tuple(arr.shape), []).append(name)

    matched: dict[str, np.ndarray] = {}
    for role, shape in expected_shapes.items():
        candidates = by_shape.get(shape, [])
        if len(candidates) != 1:
            raise ValueError(
                f"expected 1 output with shape {shape} for {role!r}, found {len(candidates)}"
            )
        matched[role] = actual_outputs[candidates[0]]
    return matched


def decode_rtmdet_pre_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    score_threshold: float = 0.3,
    iou_threshold: float = 0.6,
    max_people: int = pose_engines.MAX_PEOPLE,
) -> tuple[np.ndarray, np.ndarray]:
    """Post-processes RTMDet-nano pre-NMS TFLite outputs (`[1, 2100, 4]` boxes
    and `[1, 2100, 1]` scores) with threshold + NMS + top-K, matching the
    upstream ONNX model's embedded NMS."""
    b = boxes.reshape(-1, 4).astype(np.float64)
    s = scores.reshape(-1).astype(np.float64)
    if b.shape[0] != s.shape[0]:
        raise ValueError(f"boxes count {b.shape[0]} != scores count {s.shape[0]}")
    keep = np.where(s >= score_threshold)[0]
    if keep.size == 0:
        return np.zeros((0, 4), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    kept_boxes = b[keep]
    kept_scores = s[keep]
    nms_idx = pose_engines.nms(kept_boxes, kept_scores, iou_threshold)[:max_people]
    return kept_boxes[nms_idx], kept_scores[nms_idx]


def compare_simcc(
    onnx_x: np.ndarray,
    onnx_y: np.ndarray,
    tflite_x: np.ndarray,
    tflite_y: np.ndarray,
    split_ratio: float = 2.0,
    confident_score: float = SIMCC_CONFIDENT_SCORE,
) -> SimCCParity:
    """Compares SimCC x/y logits and decoded keypoint coordinates/scores."""
    if onnx_x.shape != tflite_x.shape or onnx_y.shape != tflite_y.shape:
        raise ValueError("SimCC shapes differ between ONNX and TFLite")
    diff_x = np.abs(onnx_x.astype(np.float64) - tflite_x.astype(np.float64))
    diff_y = np.abs(onnx_y.astype(np.float64) - tflite_y.astype(np.float64))
    o_locs, o_vals = pose_engines.decode_simcc(onnx_x, onnx_y, split_ratio=split_ratio)
    t_locs, t_vals = pose_engines.decode_simcc(
        tflite_x, tflite_y, split_ratio=split_ratio
    )
    px_err = np.linalg.norm(o_locs - t_locs, axis=-1)
    score_diff = np.abs(o_vals - t_vals)
    confident_mask = o_vals >= confident_score
    confident_max = (
        float(px_err[confident_mask].max()) if confident_mask.any() else None
    )
    return SimCCParity(
        max_abs_x=float(diff_x.max()),
        mean_abs_x=float(diff_x.mean()),
        max_abs_y=float(diff_y.max()),
        mean_abs_y=float(diff_y.mean()),
        cosine_sim_x=_cosine_similarity(onnx_x, tflite_x),
        cosine_sim_y=_cosine_similarity(onnx_y, tflite_y),
        max_px_err=float(px_err.max()),
        mean_px_err=float(px_err.mean()),
        confident_max_px_err=confident_max,
        max_score_diff=float(score_diff.max()),
    )


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    xx1 = max(float(a[0]), float(b[0]))
    yy1 = max(float(a[1]), float(b[1]))
    xx2 = min(float(a[2]), float(b[2]))
    yy2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, xx2 - xx1) * max(0.0, yy2 - yy1)
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def _synthetic_batch(
    rng: np.random.Generator, shape_nchw: tuple[int, int, int, int]
) -> np.ndarray:
    """Generates a smooth, image-like normalized tensor (normalized pixel range)
    rather than pure white noise so activations match real-image dynamic range."""
    _, c, h, w = shape_nchw
    yy = np.linspace(-1.5, 1.5, h, dtype=np.float32)[:, None]
    xx = np.linspace(-1.5, 1.5, w, dtype=np.float32)[None, :]
    base = np.sin(xx * rng.uniform(1.0, 4.0)) * np.cos(yy * rng.uniform(1.0, 4.0))
    channels = [
        base * rng.uniform(0.5, 1.5)
        + rng.normal(0.0, 0.25, size=(h, w)).astype(np.float32)
        for _ in range(c)
    ]
    return np.stack(channels, axis=0)[None].astype(np.float32)


def _run_tflite(tflite_path: Path, x_nhwc: np.ndarray) -> dict[str, np.ndarray]:
    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    interp.set_tensor(in_det["index"], x_nhwc)
    interp.invoke()
    return {
        str(o["name"]): interp.get_tensor(o["index"])
        for o in interp.get_output_details()
    }


def verify_model(
    key: str,
    entry: dict[str, Any],
    out_dir: Path,
    cache_dir: Path,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    """Verifies file integrity and ONNX-vs-TFLite parity for one model."""
    import tempfile

    import onnxruntime as ort

    if key not in export_tflite.EXPORT_SPECS:
        raise ValueError(f"unknown model key in manifest: {key!r}")
    spec = export_tflite.EXPORT_SPECS[key]
    tflite_path = out_dir / entry["filename"]
    if not tflite_path.is_file():
        raise RuntimeError(f"{key}: missing {tflite_path}")
    got_size = tflite_path.stat().st_size
    got_sha = pose_models.sha256_of(tflite_path)
    if got_size != entry["byte_size"] or got_sha != entry["sha256"]:
        raise RuntimeError(
            f"{key}: manifest digest mismatch (got {got_size} bytes, sha256={got_sha})"
        )

    src_onnx = pose_models.fetch(spec.upstream_artifact, cache_dir)
    rng = np.random.default_rng(seed)
    expected_shapes = {o.name: o.shape for o in spec.expected_outputs}

    with tempfile.TemporaryDirectory(prefix="turnip-parity-") as tmp_str:
        # For RTMDet-nano, compare against the extracted pre-NMS ONNX graph so
        # every one of the 2100 anchor boxes and scores is checked directly.
        onnx_ref = (
            export_tflite.prepare_static_onnx(
                spec, src_onnx, Path(tmp_str) / f"{key}_ref.onnx"
            )
            if spec.extract_outputs
            else src_onnx
        )
        sess = ort.InferenceSession(str(onnx_ref), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out_names = [o.name for o in sess.get_outputs()]

        if spec.postprocessing.get("decoder") == "simcc":
            worst_mean_diff = 0.0
            worst_max_diff = 0.0
            worst_cosine_sim = 1.0
            worst_confident_px: float | None = None
            worst_score_diff = 0.0
            for _ in range(samples):
                x_nchw = _synthetic_batch(rng, spec.input_shape_nchw)
                x_nhwc = np.transpose(x_nchw, (0, 2, 3, 1))
                raw_onnx = dict(
                    zip(out_names, sess.run(None, {in_name: x_nchw}), strict=True)
                )
                tf_outs = match_outputs_by_shape(
                    expected_shapes, _run_tflite(tflite_path, x_nhwc)
                )
                parity = compare_simcc(
                    raw_onnx["simcc_x"],
                    raw_onnx["simcc_y"],
                    tf_outs["simcc_x"],
                    tf_outs["simcc_y"],
                )
                worst_mean_diff = max(
                    worst_mean_diff, parity.mean_abs_x, parity.mean_abs_y
                )
                worst_max_diff = max(worst_max_diff, parity.max_abs_x, parity.max_abs_y)
                worst_cosine_sim = min(
                    worst_cosine_sim, parity.cosine_sim_x, parity.cosine_sim_y
                )
                if parity.confident_max_px_err is not None:
                    worst_confident_px = (
                        parity.confident_max_px_err
                        if worst_confident_px is None
                        else max(worst_confident_px, parity.confident_max_px_err)
                    )
                worst_score_diff = max(worst_score_diff, parity.max_score_diff)

            if worst_mean_diff > SIMCC_MAX_MEAN_ABS_DIFF:
                raise RuntimeError(
                    f"{key}: SimCC mean abs diff {worst_mean_diff:.5f} > {SIMCC_MAX_MEAN_ABS_DIFF}"
                )
            if worst_max_diff > SIMCC_MAX_ABS_DIFF:
                raise RuntimeError(
                    f"{key}: SimCC max abs diff {worst_max_diff:.5f} > {SIMCC_MAX_ABS_DIFF}"
                )
            if worst_cosine_sim < SIMCC_MIN_COSINE_SIM:
                raise RuntimeError(
                    f"{key}: SimCC cosine similarity {worst_cosine_sim:.6f} < {SIMCC_MIN_COSINE_SIM}"
                )
            if (
                worst_confident_px is not None
                and worst_confident_px > SIMCC_MAX_KEYPOINT_PX_ERR
            ):
                raise RuntimeError(
                    f"{key}: SimCC confident keypoint error {worst_confident_px:.3f}px > {SIMCC_MAX_KEYPOINT_PX_ERR}px"
                )
            return {
                "samples": samples,
                "worst_mean_abs_diff": round(worst_mean_diff, 6),
                "worst_max_abs_diff": round(worst_max_diff, 6),
                "min_cosine_sim": round(worst_cosine_sim, 6),
                "worst_max_score_diff": round(worst_score_diff, 6),
            }

        # RTMDet-nano pre-NMS boxes + scores parity.
        worst_score_mean = 0.0
        worst_box_mean = 0.0
        for _ in range(samples):
            x_nchw = _synthetic_batch(rng, spec.input_shape_nchw)
            x_nhwc = np.transpose(x_nchw, (0, 2, 3, 1))
            raw_onnx = dict(
                zip(out_names, sess.run(None, {in_name: x_nchw}), strict=True)
            )
            tf_outs = match_outputs_by_shape(
                expected_shapes, _run_tflite(tflite_path, x_nhwc)
            )
            score_mean = float(
                np.abs(
                    raw_onnx["scores"].astype(np.float64)
                    - tf_outs["scores"].astype(np.float64)
                ).mean()
            )
            box_mean = float(
                np.abs(
                    raw_onnx["boxes"].astype(np.float64)
                    - tf_outs["boxes"].astype(np.float64)
                ).mean()
            )
            worst_score_mean = max(worst_score_mean, score_mean)
            worst_box_mean = max(worst_box_mean, box_mean)

        if worst_score_mean > RTMDET_MAX_SCORE_MEAN_DIFF:
            raise RuntimeError(
                f"{key}: score mean abs diff {worst_score_mean:.5f} > {RTMDET_MAX_SCORE_MEAN_DIFF}"
            )
        if worst_box_mean > RTMDET_MAX_BOX_MEAN_DIFF:
            raise RuntimeError(
                f"{key}: box mean abs diff {worst_box_mean:.5f} > {RTMDET_MAX_BOX_MEAN_DIFF}"
            )
        return {
            "samples": samples,
            "worst_score_mean_abs_diff": round(worst_score_mean, 6),
            "worst_box_mean_abs_diff": round(worst_box_mean, 6),
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify ONNX vs. TFLite fp16 parity for exported pose models."
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Export directory containing manifest.json and .tflite files.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache" / "turnip-pose-models",
        help="Content-addressed upstream download cache.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=4,
        help="Number of seeded synthetic inputs per model (default: 4).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=20261223,
        help="PRNG seed for synthetic parity inputs (default: 20261223).",
    )
    args = parser.parse_args(argv)

    try:
        if args.samples < 1:
            raise ValueError("--samples must be >= 1")
        out_dir = args.out.expanduser().resolve()
        manifest_path = out_dir / "manifest.json"
        if not manifest_path.is_file():
            raise ValueError(f"manifest not found: {manifest_path}")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("schema_version") != export_tflite.MANIFEST_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported manifest schema_version: {manifest.get('schema_version')!r}"
            )
        models = manifest.get("models")
        if not isinstance(models, dict) or not models:
            raise ValueError("manifest has no models")

        cache_dir = args.cache.expanduser().resolve()
        for key in sorted(models):
            summary = verify_model(
                key, models[key], out_dir, cache_dir, args.samples, args.seed
            )
            print(f"parity OK {key}: {json.dumps(summary, sort_keys=True)}")
    except (ValueError, RuntimeError, OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"verify_parity: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
