"""Pinned pose-model artifacts for the RTMPose spike, and a checksummed fetch.

Every artifact is pinned by URL, byte size and sha256, the same way the
apps pin the bundled MoveNet file (`turnip-ios/Turnip/Models/README.md`).
A download whose digest disagrees is deleted and the run stops: the
spike's numbers are only comparable if every run scored the same bytes.

The RTMPose/RTMO archives are OpenMMLab's mmdeploy "onnx_sdk" exports
(Apache 2.0 code). The `body7` checkpoints were trained on seven public
datasets with mixed licences; that is fine for an offline evaluation but
is the licence question Phase 1 of the migration plan has to answer
before anything is bundled.
"""

from __future__ import annotations

import hashlib
import shutil
import tempfile
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

_MMPOSE = "https://download.openmmlab.com/mmpose/v1/projects"


@dataclass(frozen=True)
class Artifact:
    name: str
    url: str
    sha256: str
    byte_size: int
    # "zip" (an mmdeploy SDK archive holding one end2end.onnx) or "tflite".
    kind: str


ARTIFACTS: dict[str, Artifact] = {
    a.name: a
    for a in (
        Artifact(
            "movenet-multipose-lightning",
            "https://tfhub.dev/google/lite-model/movenet/multipose/lightning/tflite/float16/1?lite-format=tflite",
            "d4489f89e6bd6777a8b9a1a16189832131f84ff90d82fae729e670b84d7948dd",
            9_585_276,
            "tflite",
        ),
        Artifact(
            "rtmdet-nano-person",
            f"{_MMPOSE}/rtmposev1/onnx_sdk/rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.zip",
            "cb8f6d545a963167acb5a7c98307dcf8a46f7b451ee7e1d8abf2a1f81c26f59d",
            3_792_520,
            "zip",
        ),
        Artifact(
            "rtmpose-t-256x192",
            f"{_MMPOSE}/rtmposev1/onnx_sdk/rtmpose-t_simcc-body7_pt-body7_420e-256x192-026a1439_20230504.zip",
            "937003a70832d9cc34ea16927f504792f3133e92dda1b9c626236bbbe9e805cb",
            12_547_710,
            "zip",
        ),
        Artifact(
            "rtmpose-s-256x192",
            f"{_MMPOSE}/rtmposev1/onnx_sdk/rtmpose-s_simcc-body7_pt-body7_420e-256x192-acd4a1ef_20230504.zip",
            "7673922e531014906ca4f0f239b7e233b740146a10b632deaa2a28d45470d802",
            20_496_303,
            "zip",
        ),
        Artifact(
            "rtmpose-m-256x192",
            f"{_MMPOSE}/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip",
            "f7fbb6c5c11a1bb70f3d445e4ddec5d144ea89ad5649c081ef976f9b24a0b741",
            50_799_818,
            "zip",
        ),
        Artifact(
            "rtmpose-m-384x288",
            f"{_MMPOSE}/rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-384x288-65e718c4_20230504.zip",
            "fc6a8ccabf7a1b1c1e851e8199af5d34167757a34c59a0bc0685a0476f559096",
            51_280_419,
            "zip",
        ),
        Artifact(
            "rtmo-s-640",
            f"{_MMPOSE}/rtmo/onnx_sdk/rtmo-s_8xb32-600e_body7-640x640-dac2bf74_20231211.zip",
            "3da7ad88b209f9da8be87ba5c325610639af04de3b5c8a96649b98cd9e2848a2",
            36_442_532,
            "zip",
        ),
    )
}


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _verified(path: Path, artifact: Artifact) -> bool:
    return (
        path.exists()
        and path.stat().st_size == artifact.byte_size
        and sha256_of(path) == artifact.sha256
    )


def fetch(name: str, cache_dir: Path) -> Path:
    """Returns the model file (`.onnx` or `.tflite`) for artifact `name`,
    downloading and verifying it into `cache_dir` on first use.

    The cache is content-addressed: every path carries the artifact's
    sha256, so re-pinning an artifact under the same name can never serve
    the old bytes, and the extracted directory only appears once it is
    complete (unpacked beside it, then renamed into place)."""
    artifact = ARTIFACTS[name]
    cache_dir.mkdir(parents=True, exist_ok=True)
    suffix = ".zip" if artifact.kind == "zip" else ".tflite"
    stem = f"{artifact.name}-{artifact.sha256[:16]}"
    download = cache_dir / f"{stem}{suffix}"

    if not _verified(download, artifact):
        partial = download.with_suffix(download.suffix + ".part")
        with (
            urllib.request.urlopen(artifact.url) as response,
            partial.open("wb") as out,
        ):
            shutil.copyfileobj(response, out)
        size, got = partial.stat().st_size, sha256_of(partial)
        if size != artifact.byte_size or got != artifact.sha256:
            partial.unlink()
            raise RuntimeError(
                f"{artifact.name}: downloaded {size} bytes, sha256 {got}; pinned "
                f"{artifact.byte_size} bytes, sha256 {artifact.sha256}. "
                "The upstream file changed; re-pin deliberately, never silently."
            )
        partial.replace(download)

    if artifact.kind == "tflite":
        return download

    extracted = cache_dir / stem
    if not extracted.exists():
        tmp = Path(tempfile.mkdtemp(dir=cache_dir, prefix=f".{stem}-"))
        try:
            with zipfile.ZipFile(download) as archive:
                archive.extractall(tmp)
            tmp.replace(extracted)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    onnx = next(extracted.rglob("end2end.onnx"), None)
    if onnx is None:
        raise RuntimeError(f"{artifact.name}: no end2end.onnx in {download}")
    return onnx
