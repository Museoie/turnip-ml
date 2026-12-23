#!/usr/bin/env python3
"""Export pinned RTMPose + RTMDet-nano ONNX models to TFLite fp16.

CLI contract
------------
Inputs:
  --out DIR       Output directory for `.tflite` files and `manifest.json`.
                  Must be outside this repository checkout (large binaries are
                  published as GitHub Release assets, never committed).
  --cache DIR     Content-addressed download cache (default:
                  `~/.cache/turnip-pose-models`). Every upstream archive is
                  verified against its pinned byte size and SHA-256 in
                  `PoseModels/spike/pose_models.py`.
  --models LIST   Comma-separated subset of `rtmdet-nano,rtmpose-t,rtmpose-s`
                  (default: all three).
  --skip-parity   Skip ONNX-vs-TFLite numerical parity checks after export.

Outputs (written atomically via temp file + rename):
  <out>/rtmdet_nano_person_fp16.tflite
  <out>/rtmpose_t_256x192_fp16.tflite
  <out>/rtmpose_s_256x192_fp16.tflite
  <out>/manifest.json

Determinism:
  `manifest.json` is written with `sort_keys=True`, no timestamps, and no
  absolute host paths. Upstream ONNX inputs are pinned by SHA-256 and
  simplified with fixed batch-1 shapes before conversion.

Fail-closed & exit codes:
  0  All requested models exported (and passed parity unless `--skip-parity`).
  2  Invalid CLI arguments, output path inside checkout, checksum mismatch,
     unexpected tensor shape/dtype, unsupported Flex/custom ops, or parity
     failure. Errors are printed to stderr as `export_tflite: error: <msg>`.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SPIKE_DIR = Path(__file__).resolve().parent.parent / "spike"
if str(_SPIKE_DIR) not in sys.path:
    sys.path.insert(0, str(_SPIKE_DIR))

import pose_io
import pose_models


@dataclass(frozen=True)
class OutputSpec:
    name: str
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class ExportSpec:
    """Declarative specification for one ONNX -> TFLite fp16 export."""

    key: str
    upstream_artifact: str
    output_filename: str
    input_name: str
    input_shape_nchw: tuple[int, int, int, int]
    input_shape_nhwc: tuple[int, int, int, int]
    expected_outputs: tuple[OutputSpec, ...]
    preprocessing: dict[str, Any]
    postprocessing: dict[str, Any]
    code_license: str
    training_datasets: tuple[str, ...]
    # Optional pre-NMS subgraph extraction: maps upstream ONNX tensor name -> clean output name.
    extract_outputs: tuple[tuple[str, str], ...] = ()


EXPORT_SPECS: dict[str, ExportSpec] = {
    spec.key: spec
    for spec in (
        ExportSpec(
            key="rtmdet-nano",
            upstream_artifact="rtmdet-nano-person",
            output_filename="rtmdet_nano_person_fp16.tflite",
            input_name="input",
            input_shape_nchw=(1, 3, 320, 320),
            input_shape_nhwc=(1, 320, 320, 3),
            expected_outputs=(
                OutputSpec("boxes", (1, 2100, 4), "float32"),
                OutputSpec("scores", (1, 2100, 1), "float32"),
            ),
            preprocessing={
                "color_space": "BGR",
                "layout": "NHWC",
                "letterbox": "top_left",
                "pad_value": 114,
                "mean": [103.53, 116.28, 123.675],
                "std": [57.375, 57.12, 58.395],
                "normalize": "(pixel - mean) / std",
            },
            postprocessing={
                "box_format": "xyxy_input_pixels",
                "scores_activated": "sigmoid",
                "nms_iou_threshold": 0.6,
                "default_score_threshold": 0.3,
                "max_people": 6,
            },
            code_license="Apache-2.0",
            training_datasets=("COCO (CC-BY-4.0)", "Objects365 (CC-BY-4.0)"),
            # Strip dynamic ONNX NonMaxSuppression tail so the TFLite graph is
            # 100% static-shape builtin ops (no Flex delegate on iOS/Android).
            extract_outputs=(("1442", "boxes"), ("1415", "scores")),
        ),
        ExportSpec(
            key="rtmpose-t",
            upstream_artifact="rtmpose-t-256x192",
            output_filename="rtmpose_t_256x192_fp16.tflite",
            input_name="input",
            input_shape_nchw=(1, 3, 256, 192),
            input_shape_nhwc=(1, 256, 192, 3),
            expected_outputs=(
                OutputSpec("simcc_x", (1, 17, 384), "float32"),
                OutputSpec("simcc_y", (1, 17, 512), "float32"),
            ),
            preprocessing={
                "color_space": "RGB",
                "layout": "NHWC",
                "crop_padding": 1.25,
                "mean": [123.675, 116.28, 103.53],
                "std": [58.395, 57.12, 57.375],
                "normalize": "(pixel - mean) / std",
            },
            postprocessing={
                "decoder": "simcc",
                "keypoint_count": 17,
                "keypoint_order": "coco17",
                "simcc_split_ratio": 2.0,
                "score_rule": "mean_of_axis_peaks",
            },
            code_license="Apache-2.0",
            training_datasets=(
                "body7 (COCO, AIC, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18)",
            ),
        ),
        ExportSpec(
            key="rtmpose-s",
            upstream_artifact="rtmpose-s-256x192",
            output_filename="rtmpose_s_256x192_fp16.tflite",
            input_name="input",
            input_shape_nchw=(1, 3, 256, 192),
            input_shape_nhwc=(1, 256, 192, 3),
            expected_outputs=(
                OutputSpec("simcc_x", (1, 17, 384), "float32"),
                OutputSpec("simcc_y", (1, 17, 512), "float32"),
            ),
            preprocessing={
                "color_space": "RGB",
                "layout": "NHWC",
                "crop_padding": 1.25,
                "mean": [123.675, 116.28, 103.53],
                "std": [58.395, 57.12, 57.375],
                "normalize": "(pixel - mean) / std",
            },
            postprocessing={
                "decoder": "simcc",
                "keypoint_count": 17,
                "keypoint_order": "coco17",
                "simcc_split_ratio": 2.0,
                "score_rule": "mean_of_axis_peaks",
            },
            code_license="Apache-2.0",
            training_datasets=(
                "body7 (COCO, AIC, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18)",
            ),
        ),
    )
}

MANIFEST_SCHEMA_VERSION = 1


def prepare_static_onnx(spec: ExportSpec, src_onnx: Path, dst_onnx: Path) -> Path:
    """Extracts any requested pre-NMS subgraph and folds dynamic shapes to
    static batch-1 via `onnxsim` so `onnx2tf` preserves SimCC channel layout."""
    import onnx
    import onnxsim
    from onnx.utils import extract_model

    working = src_onnx
    if spec.extract_outputs:
        raw_names = [raw for raw, _ in spec.extract_outputs]
        extracted = dst_onnx.with_suffix(".extracted.onnx")
        extract_model(str(src_onnx), str(extracted), [spec.input_name], raw_names)
        model = onnx.load(str(extracted))
        rename = dict(spec.extract_outputs)
        for node in model.graph.node:
            for i, out_name in enumerate(node.output):
                if out_name in rename:
                    node.output[i] = rename[out_name]
        for out_val in model.graph.output:
            if out_val.name in rename:
                out_val.name = rename[out_val.name]
        onnx.checker.check_model(model)
        onnx.save(model, str(extracted))
        working = extracted

    model = onnx.load(str(working))
    simplified, ok = onnxsim.simplify(
        model,
        overwrite_input_shapes={spec.input_name: list(spec.input_shape_nchw)},
    )
    if not ok:
        raise RuntimeError(f"{spec.key}: onnxsim simplification check failed")
    onnx.checker.check_model(simplified)
    onnx.save(simplified, str(dst_onnx))
    return dst_onnx


def _onnx2tf_executable() -> str:
    candidate = Path(sys.executable).parent / "onnx2tf"
    if candidate.is_file():
        return str(candidate)
    found = shutil.which("onnx2tf")
    if found:
        return found
    raise RuntimeError(
        "onnx2tf executable not found; install PoseModels/export/requirements-export.txt"
    )


def convert_onnx_to_tflite_fp16(
    spec: ExportSpec, static_onnx: Path, work_dir: Path
) -> Path:
    """Runs `onnx2tf` with the standard `tf_converter` backend (float32 I/O,
    float16 weights, TFLite builtin ops only) and returns the fp16 `.tflite`."""
    out_dir = work_dir / f"{spec.key}_tf"
    cmd = [
        _onnx2tf_executable(),
        "-i",
        str(static_onnx),
        "-o",
        str(out_dir),
        "-tb",
        "tf_converter",
        "-osd",
        "--non_verbose",
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        tail = "\n".join(
            (result.stdout + "\n" + result.stderr).strip().splitlines()[-20:]
        )
        raise RuntimeError(
            f"{spec.key}: onnx2tf failed (exit {result.returncode}):\n{tail}"
        )
    matches = sorted(out_dir.glob("*_float16.tflite"))
    if len(matches) != 1:
        raise RuntimeError(
            f"{spec.key}: expected 1 *_float16.tflite in {out_dir}, found {len(matches)}"
        )
    return matches[0]


def inspect_tflite(
    spec: ExportSpec, tflite_path: Path
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Loads the exported `.tflite` in LiteRT, verifies expected input/output
    shapes and dtypes, and returns normalized tensor metadata lists."""
    from ai_edge_litert.interpreter import Interpreter

    interp = Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()

    inputs = [
        {
            "name": str(d["name"]),
            "shape": [int(x) for x in d["shape"]],
            "dtype": str(d["dtype"].__name__),
        }
        for d in interp.get_input_details()
    ]
    outputs = [
        {
            "name": str(d["name"]),
            "shape": [int(x) for x in d["shape"]],
            "dtype": str(d["dtype"].__name__),
        }
        for d in interp.get_output_details()
    ]

    if len(inputs) != 1:
        raise RuntimeError(f"{spec.key}: expected 1 input tensor, got {len(inputs)}")
    if tuple(inputs[0]["shape"]) != spec.input_shape_nhwc:
        raise RuntimeError(
            f"{spec.key}: input shape {inputs[0]['shape']} != expected {list(spec.input_shape_nhwc)}"
        )
    if inputs[0]["dtype"] != "float32":
        raise RuntimeError(
            f"{spec.key}: input dtype {inputs[0]['dtype']} != expected float32"
        )

    expected_by_shape = {o.shape: o for o in spec.expected_outputs}
    if len(outputs) != len(spec.expected_outputs):
        raise RuntimeError(
            f"{spec.key}: expected {len(spec.expected_outputs)} outputs, got {len(outputs)}"
        )
    matched_outputs: list[dict[str, Any]] = []
    seen_shapes: set[tuple[int, ...]] = set()
    for out in outputs:
        raw_shape = out["shape"]
        assert isinstance(raw_shape, list)
        shape_tuple = tuple(int(dim) for dim in raw_shape)
        if shape_tuple not in expected_by_shape or shape_tuple in seen_shapes:
            raise RuntimeError(
                f"{spec.key}: unexpected output tensor {out['name']} with shape {raw_shape}"
            )
        exp = expected_by_shape[shape_tuple]
        if out["dtype"] != exp.dtype:
            raise RuntimeError(
                f"{spec.key}: output {exp.name} dtype {out['dtype']} != expected {exp.dtype}"
            )
        seen_shapes.add(shape_tuple)
        matched_outputs.append(
            {
                "role": exp.name,
                "tflite_name": out["name"],
                "shape": out["shape"],
                "dtype": out["dtype"],
            }
        )
    # Deterministic order matching spec.expected_outputs.
    order = {o.name: i for i, o in enumerate(spec.expected_outputs)}
    matched_outputs.sort(key=lambda item: order[item["role"]])
    return inputs, matched_outputs


def build_model_entry(
    spec: ExportSpec,
    tflite_path: Path,
    inputs: list[dict[str, Any]],
    outputs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Builds the deterministic `manifest.json` entry for one exported model."""
    upstream = pose_models.ARTIFACTS[spec.upstream_artifact]
    return {
        "filename": spec.output_filename,
        "byte_size": tflite_path.stat().st_size,
        "sha256": pose_models.sha256_of(tflite_path),
        "format": "tflite",
        "quantization": "float16_weights_float32_io",
        "inputs": inputs,
        "outputs": outputs,
        "preprocessing": spec.preprocessing,
        "postprocessing": spec.postprocessing,
        "upstream": {
            "artifact": upstream.name,
            "url": upstream.url,
            "archive_byte_size": upstream.byte_size,
            "archive_sha256": upstream.sha256,
            "code_license": spec.code_license,
            "training_datasets": list(spec.training_datasets),
        },
    }


def build_manifest(models: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Assembles the deterministic top-level manifest dictionary."""
    return {
        "schema_version": MANIFEST_SCHEMA_VERSION,
        "models": {k: models[k] for k in sorted(models)},
    }


def write_bytes_atomic(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.")
    tmp = Path(tmp_name)
    try:
        with open(fd, "wb") as out_f, src.open("rb") as in_f:
            shutil.copyfileobj(in_f, out_f)
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def write_json_atomic(payload: dict[str, Any], dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=dst.parent, prefix=f".{dst.name}.")
    tmp = Path(tmp_name)
    try:
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        with open(fd, "w", encoding="utf-8") as out_f:
            out_f.write(text)
        tmp.replace(dst)
    finally:
        if tmp.exists():
            tmp.unlink()


def parse_model_keys(raw: str) -> list[str]:
    keys = [part.strip() for part in raw.split(",") if part.strip()]
    if not keys:
        raise ValueError("--models must name at least one model")
    unknown = [k for k in keys if k not in EXPORT_SPECS]
    if unknown:
        valid = ", ".join(sorted(EXPORT_SPECS))
        raise ValueError(f"unknown model(s): {', '.join(unknown)}; choose from {valid}")
    # Preserve order while deduplicating.
    return list(dict.fromkeys(keys))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Export pinned RTMPose + RTMDet-nano ONNX models to TFLite fp16."
    )
    parser.add_argument(
        "--out",
        required=True,
        type=Path,
        help="Output directory outside this git checkout.",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path.home() / ".cache" / "turnip-pose-models",
        help="Content-addressed upstream download cache.",
    )
    parser.add_argument(
        "--models",
        default=",".join(EXPORT_SPECS),
        help=f"Comma-separated models to export (default: {','.join(EXPORT_SPECS)}).",
    )
    parser.add_argument(
        "--skip-parity",
        action="store_true",
        help="Skip ONNX-vs-TFLite numerical parity verification after export.",
    )
    args = parser.parse_args(argv)

    try:
        out_dir = args.out.expanduser().resolve()
        if pose_io.inside_checkout(out_dir):
            raise ValueError(
                f"--out ({out_dir}) is inside the git checkout; keep binary model artifacts outside git"
            )
        model_keys = parse_model_keys(args.models)
        cache_dir = args.cache.expanduser().resolve()

        entries: dict[str, dict[str, Any]] = {}
        with tempfile.TemporaryDirectory(prefix="turnip-tflite-export-") as tmp_str:
            work_dir = Path(tmp_str)
            for key in model_keys:
                spec = EXPORT_SPECS[key]
                src_onnx = pose_models.fetch(spec.upstream_artifact, cache_dir)
                static_onnx = prepare_static_onnx(
                    spec, src_onnx, work_dir / f"{spec.key}_static.onnx"
                )
                raw_tflite = convert_onnx_to_tflite_fp16(spec, static_onnx, work_dir)
                inputs, outputs = inspect_tflite(spec, raw_tflite)
                dst_tflite = out_dir / spec.output_filename
                write_bytes_atomic(raw_tflite, dst_tflite)
                entries[key] = build_model_entry(spec, dst_tflite, inputs, outputs)
                print(
                    f"exported {key}: {spec.output_filename} "
                    f"({entries[key]['byte_size']:,} bytes, sha256={entries[key]['sha256'][:16]}...)"
                )

        manifest = build_manifest(entries)
        manifest_path = out_dir / "manifest.json"
        write_json_atomic(manifest, manifest_path)
        print(f"wrote {manifest_path.name} ({len(entries)} models)")

        if not args.skip_parity:
            import verify_parity

            parity_rc = verify_parity.main(
                ["--out", str(out_dir), "--cache", str(cache_dir)]
            )
            if parity_rc != 0:
                return parity_rc
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        print(f"export_tflite: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
