"""Pose engines for the RTMPose spike: MoveNet MultiPose (the reference) and
the RTMPose / RTMO candidates, all returning the same `Person` list.

The geometry helpers are pure functions on purpose: they are the reference
the Swift and Kotlin ports (migration plan §5–6) are checked against, and
they are unit-tested in `test_pose_spike.py` without any model file.

Coordinates: every `Person` is in source-frame **pixels** of the upright
(display-orientation) frame. `pose_io` normalizes to frame fractions, the
space `PoseKeypoint.x/y` and TKP1 use.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pose_models

KEYPOINT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]
N_KEYPOINTS = len(KEYPOINT_NAMES)

# DetectedPerson.maximumCount on both apps.
MAX_PEOPLE = 6


@dataclass
class Person:
    box: np.ndarray  # (4,) x1, y1, x2, y2 in frame pixels
    score: float  # what the engine ranks people by; the app's primary is the max
    keypoints: np.ndarray  # (17, 3) x_px, y_px, confidence (raw, uncalibrated)
    detector_score: float | None = None


@dataclass
class Timing:
    """Wall-clock milliseconds for one frame, split by stage."""

    detect_ms: float = 0.0
    pose_ms: float = 0.0
    people: int = 0

    @property
    def total_ms(self) -> float:
        return self.detect_ms + self.pose_ms


class Engine(Protocol):
    name: str
    artifacts: list[str]

    def __call__(self, frame_bgr: np.ndarray) -> tuple[list[Person], Timing]: ...


# --------------------------------------------------------------------------
# Pure geometry (mirrored by the app ports)
# --------------------------------------------------------------------------


def swift_round(x: float) -> float:
    """Swift's `.rounded()`: half away from zero, not Python's banker's rounding."""
    return math.copysign(math.floor(abs(x) + 0.5), x)


def movenet_input_size(
    width: int, height: int, long_side: int = 384, multiple: int = 32
) -> tuple[int, int]:
    """`FramePreprocessor(fitting:longSide:)`: the long side is `long_side`,
    the short side scaled to match and rounded up to `multiple`."""
    aspect = min(width, height) / max(width, height)
    scaled_short = swift_round(long_side * aspect)
    short_side = max(int(math.ceil(scaled_short / multiple) * multiple), multiple)
    return (long_side, short_side) if width >= height else (short_side, long_side)


def centered_letterbox(
    image: np.ndarray, target_w: int, target_h: int
) -> tuple[np.ndarray, float, float, float]:
    """`FramePreprocessor.letterboxGeometry`: uniform scale, centred, black pad.
    Returns (canvas, scale, offset_x, offset_y)."""
    import cv2

    h, w = image.shape[:2]
    scale = min(target_w / w, target_h / h)
    offset_x = (target_w - w * scale) / 2
    offset_y = (target_h - h * scale) / 2
    matrix = np.array([[scale, 0, offset_x], [0, scale, offset_y]], dtype=np.float64)
    canvas = cv2.warpAffine(
        image,
        matrix,
        (target_w, target_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )
    return canvas, scale, offset_x, offset_y


def top_left_letterbox(
    image: np.ndarray, size: int, pad_value: int = 114
) -> tuple[np.ndarray, float]:
    """mmdet/mmpose `Resize(keep_ratio) + Pad`: image at the top-left, grey
    pad to the bottom and right. Returns (canvas, ratio)."""
    import cv2

    h, w = image.shape[:2]
    ratio = min(size / h, size / w)
    resized = cv2.resize(
        image, (int(w * ratio), int(h * ratio)), interpolation=cv2.INTER_LINEAR
    )
    canvas = np.full((size, size, 3), pad_value, dtype=np.uint8)
    canvas[: resized.shape[0], : resized.shape[1]] = resized
    return canvas, ratio


def box_to_center_scale(
    box: np.ndarray, aspect_w_over_h: float, padding: float = 1.25
) -> tuple[np.ndarray, np.ndarray]:
    """mmpose `TopDownGetBboxCenterScale` then the aspect fix in
    `TopDownAffine`: grow the box by `padding`, then widen or heighten it to
    the model's input aspect. Returns (center (2,), scale (2,) = w, h)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    center = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
    w, h = (x2 - x1) * padding, (y2 - y1) * padding
    if w > h * aspect_w_over_h:
        h = w / aspect_w_over_h
    else:
        w = h * aspect_w_over_h
    return center, np.array([w, h])


def crop_matrix(
    center: np.ndarray, scale: np.ndarray, out_w: int, out_h: int
) -> np.ndarray:
    """The 2×3 affine taking the (center, scale) box onto the out_w×out_h
    input. With rotation 0 and the aspect already fixed this is a uniform
    scale plus translation — the same matrix mmpose's `get_warp_matrix` builds."""
    s = out_w / scale[0]
    return np.array(
        [[s, 0, out_w / 2 - s * center[0]], [0, s, out_h / 2 - s * center[1]]],
        dtype=np.float64,
    )


def decode_simcc(
    simcc_x: np.ndarray, simcc_y: np.ndarray, split_ratio: float = 2.0
) -> tuple[np.ndarray, np.ndarray]:
    """SimCC → (locations in model-input pixels (N, K, 2), scores (N, K)).
    Score is the mean of the two axes' peak values (mmpose/rtmlib 2D rule);
    it is not a probability, which is why the spike fits a calibration."""
    x_locs = np.argmax(simcc_x, axis=-1).astype(np.float64)
    y_locs = np.argmax(simcc_y, axis=-1).astype(np.float64)
    vals = 0.5 * (np.max(simcc_x, axis=-1) + np.max(simcc_y, axis=-1))
    locs = np.stack([x_locs, y_locs], axis=-1) / split_ratio
    return locs, vals


def input_to_frame(
    locs: np.ndarray, center: np.ndarray, scale: np.ndarray, in_w: int, in_h: int
) -> np.ndarray:
    """Inverse of `crop_matrix` for points: model-input pixels → frame pixels."""
    return locs / np.array([in_w, in_h]) * scale + center - scale / 2


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> list[int]:
    order = list(np.argsort(-scores))
    keep: list[int] = []
    while order:
        i = order.pop(0)
        keep.append(int(i))
        rest = np.array(order, dtype=int)
        if rest.size == 0:
            break
        xx1 = np.maximum(boxes[i, 0], boxes[rest, 0])
        yy1 = np.maximum(boxes[i, 1], boxes[rest, 1])
        xx2 = np.minimum(boxes[i, 2], boxes[rest, 2])
        yy2 = np.minimum(boxes[i, 3], boxes[rest, 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        area_i = (boxes[i, 2] - boxes[i, 0]) * (boxes[i, 3] - boxes[i, 1])
        area_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(area_i + area_r - inter, 1e-9)
        order = [int(j) for j, o in zip(rest, iou, strict=True) if o <= iou_threshold]
    return keep


def parse_movenet_multipose(
    values: np.ndarray,
    scale: float,
    offset_x: float,
    offset_y: float,
    in_w: int,
    in_h: int,
    min_score: float = 0.25,
) -> list[Person]:
    """`DetectedPerson.parse` + `LetterboxMapping.frameNormalized`, in pixels.
    `values` is the `[6, 56]` output: 17 × (y, x, score), box (ymin, xmin,
    ymax, xmax), person score — all in the padded input's normalized space."""
    people = []
    for row in values.reshape(-1, 56):
        score = float(row[55])
        if score < min_score:
            continue
        kp = row[:51].reshape(17, 3)
        xs = (kp[:, 1] * in_w - offset_x) / scale
        ys = (kp[:, 0] * in_h - offset_y) / scale
        ymin, xmin, ymax, xmax = row[51:55]
        box = np.array(
            [
                (xmin * in_w - offset_x) / scale,
                (ymin * in_h - offset_y) / scale,
                (xmax * in_w - offset_x) / scale,
                (ymax * in_h - offset_y) / scale,
            ]
        )
        people.append(
            Person(
                box=box, score=score, keypoints=np.stack([xs, ys, kp[:, 2]], axis=-1)
            )
        )
    return people


# --------------------------------------------------------------------------
# Engines
# --------------------------------------------------------------------------


def _onnx_session(path: Path, threads: int) -> Any:
    import onnxruntime as ort

    options = ort.SessionOptions()
    if threads > 0:
        options.intra_op_num_threads = threads
    return ort.InferenceSession(
        str(path), sess_options=options, providers=["CPUExecutionProvider"]
    )


@dataclass
class MoveNetEngine:
    """The app's current engine, through LiteRT, at the app's input size.
    Running it here checks the harness against the app's saved pose (same
    frames, same numbers within resampling noise) before trusting any
    comparison with the candidates."""

    cache_dir: Path
    threads: int = 0
    name: str = "movenet"
    artifacts: list[str] = field(
        default_factory=lambda: ["movenet-multipose-lightning"]
    )
    _interpreter: Any = None
    _allocated: tuple[int, int] | None = None

    def __post_init__(self) -> None:
        from ai_edge_litert.interpreter import Interpreter

        path = pose_models.fetch(self.artifacts[0], self.cache_dir)
        self._interpreter = Interpreter(
            model_path=str(path), num_threads=self.threads or None
        )

    def __call__(self, frame_bgr: np.ndarray) -> tuple[list[Person], Timing]:
        import cv2

        h, w = frame_bgr.shape[:2]
        in_w, in_h = movenet_input_size(w, h)
        interp = self._interpreter
        if self._allocated != (in_w, in_h):
            interp.resize_tensor_input(
                interp.get_input_details()[0]["index"], [1, in_h, in_w, 3]
            )
            interp.allocate_tensors()
            self._allocated = (in_w, in_h)
        canvas, scale, ox, oy = centered_letterbox(
            cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB), in_w, in_h
        )
        start = time.perf_counter()
        interp.set_tensor(
            interp.get_input_details()[0]["index"], canvas[None].astype(np.uint8)
        )
        interp.invoke()
        values = interp.get_tensor(interp.get_output_details()[0]["index"])[0]
        elapsed = (time.perf_counter() - start) * 1000
        people = parse_movenet_multipose(values, scale, ox, oy, in_w, in_h)
        return people, Timing(pose_ms=elapsed, people=len(people))


_RTMDET_MEAN_BGR = np.array([103.53, 116.28, 123.675])
_RTMDET_STD_BGR = np.array([57.375, 57.12, 58.395])
_RTMPOSE_MEAN_RGB = np.array([123.675, 116.28, 103.53])
_RTMPOSE_STD_RGB = np.array([58.395, 57.12, 57.375])


@dataclass
class TopDownEngine:
    """RTMDet-nano finds people; RTMPose runs once on each person's crop,
    all crops batched into one call (the shape the app ports should take)."""

    name: str
    pose_artifact: str
    input_w: int
    input_h: int
    cache_dir: Path
    threads: int = 0
    detector_threshold: float = 0.3
    max_people: int = MAX_PEOPLE
    detector_artifact: str = "rtmdet-nano-person"
    detector_size: int = 320
    artifacts: list[str] = field(default_factory=list)
    _det: Any = None
    _pose: Any = None

    def __post_init__(self) -> None:
        self.artifacts = [self.detector_artifact, self.pose_artifact]
        self._det = _onnx_session(
            pose_models.fetch(self.detector_artifact, self.cache_dir), self.threads
        )
        self._pose = _onnx_session(
            pose_models.fetch(self.pose_artifact, self.cache_dir), self.threads
        )

    def detect(self, frame_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        canvas, ratio = top_left_letterbox(frame_bgr, self.detector_size)
        tensor = (
            ((canvas - _RTMDET_MEAN_BGR) / _RTMDET_STD_BGR)
            .transpose(2, 0, 1)[None]
            .astype(np.float32)
        )
        dets, labels = self._det.run(None, {self._det.get_inputs()[0].name: tensor})
        dets = dets[0]
        keep = (dets[:, 4] >= self.detector_threshold) & (labels[0] == 0)
        dets = dets[keep]
        dets = dets[np.argsort(-dets[:, 4])][: self.max_people]
        return dets[:, :4] / ratio, dets[:, 4]

    def __call__(self, frame_bgr: np.ndarray) -> tuple[list[Person], Timing]:
        import cv2

        t0 = time.perf_counter()
        boxes, scores = self.detect(frame_bgr)
        t1 = time.perf_counter()
        if len(boxes) == 0:
            return [], Timing(detect_ms=(t1 - t0) * 1000)

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        crops, geometry = [], []
        for box in boxes:
            center, scale = box_to_center_scale(box, self.input_w / self.input_h)
            crop = cv2.warpAffine(
                rgb,
                crop_matrix(center, scale, self.input_w, self.input_h),
                (self.input_w, self.input_h),
                flags=cv2.INTER_LINEAR,
            )
            crops.append(
                ((crop - _RTMPOSE_MEAN_RGB) / _RTMPOSE_STD_RGB).transpose(2, 0, 1)
            )
            geometry.append((center, scale))
        batch = np.stack(crops).astype(np.float32)
        simcc_x, simcc_y = self._pose.run(
            None, {self._pose.get_inputs()[0].name: batch}
        )
        t3 = time.perf_counter()
        locs, vals = decode_simcc(simcc_x, simcc_y)

        people = []
        for i, (center, scale) in enumerate(geometry):
            xy = input_to_frame(locs[i], center, scale, self.input_w, self.input_h)
            people.append(
                Person(
                    box=boxes[i].astype(np.float64),
                    score=float(scores[i]),
                    keypoints=np.concatenate([xy, vals[i][:, None]], axis=-1),
                    detector_score=float(scores[i]),
                )
            )
        # Crop preparation is charged to the pose stage: on device it is per person too.
        return people, Timing(
            detect_ms=(t1 - t0) * 1000, pose_ms=(t3 - t1) * 1000, people=len(people)
        )


@dataclass
class RTMOEngine:
    """RTMO: one-stage multi-person pose, the no-detector control."""

    cache_dir: Path
    threads: int = 0
    score_threshold: float = 0.3
    nms_threshold: float = 0.65
    max_people: int = MAX_PEOPLE
    size: int = 640
    name: str = "rtmo-s"
    artifacts: list[str] = field(default_factory=lambda: ["rtmo-s-640"])
    _session: Any = None

    def __post_init__(self) -> None:
        self._session = _onnx_session(
            pose_models.fetch(self.artifacts[0], self.cache_dir), self.threads
        )

    def __call__(self, frame_bgr: np.ndarray) -> tuple[list[Person], Timing]:
        canvas, ratio = top_left_letterbox(frame_bgr, self.size)
        tensor = canvas.astype(np.float32).transpose(2, 0, 1)[None]
        start = time.perf_counter()
        dets, keypoints = self._session.run(
            None, {self._session.get_inputs()[0].name: tensor}
        )
        elapsed = (time.perf_counter() - start) * 1000
        boxes, scores = dets[0, :, :4] / ratio, dets[0, :, 4]
        kps = keypoints[0].astype(np.float64)
        kps[..., :2] /= ratio
        candidates = np.where(scores >= self.score_threshold)[0]
        kept = [
            int(candidates[i])
            for i in nms(boxes[candidates], scores[candidates], self.nms_threshold)
        ]
        kept = kept[: self.max_people]
        people = [
            Person(
                box=boxes[i].astype(np.float64),
                score=float(scores[i]),
                keypoints=kps[i],
                detector_score=float(scores[i]),
            )
            for i in kept
        ]
        return people, Timing(pose_ms=elapsed, people=len(people))


ENGINE_NAMES = [
    "movenet",
    "rtmpose-t",
    "rtmpose-s",
    "rtmpose-m",
    "rtmpose-m-384",
    "rtmo-s",
]


def build_engine(
    name: str, cache_dir: Path, threads: int = 0, detector_threshold: float = 0.3
) -> Engine:
    if name == "movenet":
        return MoveNetEngine(cache_dir=cache_dir, threads=threads)
    if name == "rtmo-s":
        return RTMOEngine(
            cache_dir=cache_dir, threads=threads, score_threshold=detector_threshold
        )
    top_down = {
        "rtmpose-t": ("rtmpose-t-256x192", 192, 256),
        "rtmpose-s": ("rtmpose-s-256x192", 192, 256),
        "rtmpose-m": ("rtmpose-m-256x192", 192, 256),
        "rtmpose-m-384": ("rtmpose-m-384x288", 288, 384),
    }
    if name not in top_down:
        raise ValueError(
            f"unknown engine {name!r}; choose from {', '.join(ENGINE_NAMES)}"
        )
    artifact, w, h = top_down[name]
    return TopDownEngine(
        name=name,
        pose_artifact=artifact,
        input_w=w,
        input_h=h,
        cache_dir=cache_dir,
        threads=threads,
        detector_threshold=detector_threshold,
    )
