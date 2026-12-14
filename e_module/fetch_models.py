"""Download and extract offline Chinese TTS, vocoder, and ASR models for E-module."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Dict, List
from urllib.request import Request, urlopen

E_MODULE_DIR = Path(__file__).resolve().parent
SHERPA_MODELS_DIR = E_MODULE_DIR / "models" / "sherpa"

RELEASES_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"

ARTIFACTS: Dict[str, Dict[str, str]] = {
    "matcha_archive": {
        "url": f"{RELEASES_BASE}/tts-models/matcha-icefall-zh-baker.tar.bz2",
        "filename": "matcha-icefall-zh-baker.tar.bz2",
        "target_dir": "matcha-icefall-zh-baker",
        "kind": "tar_tts",
    },
    "vocos_file": {
        "url": f"{RELEASES_BASE}/vocoder-models/vocos-22khz-univ.onnx",
        "filename": "vocos-22khz-univ.onnx",
        "target_file": "vocos-22khz-univ.onnx",
        "kind": "single_onnx",
    },
    "hifigan_v1": {
        "url": f"{RELEASES_BASE}/vocoder-models/hifigan_v1.onnx",
        "filename": "hifigan_v1.onnx",
        "target_file": "hifigan_v1.onnx",
        "kind": "single_onnx",
    },
    "hifigan_v2": {
        "url": f"{RELEASES_BASE}/vocoder-models/hifigan_v2.onnx",
        "filename": "hifigan_v2.onnx",
        "target_file": "hifigan_v2.onnx",
        "kind": "single_onnx",
    },
    "hifigan_v3": {
        "url": f"{RELEASES_BASE}/vocoder-models/hifigan_v3.onnx",
        "filename": "hifigan_v3.onnx",
        "target_file": "hifigan_v3.onnx",
        "kind": "single_onnx",
    },
    "vits_archive": {
        "url": f"{RELEASES_BASE}/tts-models/vits-icefall-zh-aishell3.tar.bz2",
        "filename": "vits-icefall-zh-aishell3.tar.bz2",
        "target_dir": "vits-icefall-zh-aishell3",
        "kind": "tar_tts",
    },
    "piper_huayan": {
        "url": f"{RELEASES_BASE}/tts-models/vits-piper-zh_CN-huayan-medium.tar.bz2",
        "filename": "vits-piper-zh_CN-huayan-medium.tar.bz2",
        "target_dir": "vits-piper-zh_CN-huayan-medium",
        "kind": "tar_tts",
    },
    "piper_xiaoya_fp32": {
        "url": f"{RELEASES_BASE}/tts-models/vits-piper-zh_CN-xiao_ya-medium.tar.bz2",
        "filename": "vits-piper-zh_CN-xiao_ya-medium.tar.bz2",
        "target_dir": "vits-piper-zh_CN-xiao_ya-medium",
        "kind": "tar_tts",
    },
    "piper_xiaoya_fp16": {
        "url": f"{RELEASES_BASE}/tts-models/vits-piper-zh_CN-xiao_ya-medium-fp16.tar.bz2",
        "filename": "vits-piper-zh_CN-xiao_ya-medium-fp16.tar.bz2",
        "target_dir": "vits-piper-zh_CN-xiao_ya-medium-fp16",
        "kind": "tar_tts",
    },
    "piper_xiaoya_int8": {
        "url": f"{RELEASES_BASE}/tts-models/vits-piper-zh_CN-xiao_ya-medium-int8.tar.bz2",
        "filename": "vits-piper-zh_CN-xiao_ya-medium-int8.tar.bz2",
        "target_dir": "vits-piper-zh_CN-xiao_ya-medium-int8",
        "kind": "tar_tts",
    },
    "vits_fanchen_c": {
        "url": f"{RELEASES_BASE}/tts-models/vits-zh-hf-fanchen-C.tar.bz2",
        "filename": "vits-zh-hf-fanchen-C.tar.bz2",
        "target_dir": "vits-zh-hf-fanchen-C",
        "kind": "tar_tts",
    },
    "melotts_zh_en": {
        "url": f"{RELEASES_BASE}/tts-models/vits-melo-tts-zh_en.tar.bz2",
        "filename": "vits-melo-tts-zh_en.tar.bz2",
        "target_dir": "vits-melo-tts-zh_en",
        "kind": "tar_tts",
    },
    "sensevoice_int8": {
        "url": f"{RELEASES_BASE}/asr-models/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
        "filename": "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17.tar.bz2",
        "target_dir": "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17",
        "kind": "tar_asr",
    },
}

PHASE3_EXTRA_ARTIFACTS = (
    "piper_huayan",
    "piper_xiaoya_fp32",
    "piper_xiaoya_fp16",
    "piper_xiaoya_int8",
    "vits_fanchen_c",
    "melotts_zh_en",
    "hifigan_v1",
    "hifigan_v2",
    "hifigan_v3",
    "sensevoice_int8",
)


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"下载 {dest.name} <- {url}", flush=True)
    if shutil.which("curl"):
        res = subprocess.run(
            ["curl", "-fL", "--retry", "5", "--retry-delay", "2", "-C", "-", "-o", str(dest), url],
            check=False,
        )
        if res.returncode == 0 and dest.is_file() and dest.stat().st_size > 0:
            return
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=300) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def _extract_tar_bz2(archive_path: Path, dest_parent: Path, expected_dir_name: str) -> Path:
    dest_dir = dest_parent / expected_dir_name
    tmp_dir = dest_parent / f".tmp_{expected_dir_name}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:bz2") as tar:
        tar.extractall(tmp_dir)
    extracted = tmp_dir / expected_dir_name
    if not extracted.is_dir():
        subdirs = [p for p in tmp_dir.iterdir() if p.is_dir()]
        if len(subdirs) == 1:
            extracted = subdirs[0]
        else:
            raise RuntimeError(f"Unexpected archive structure in {archive_path}: {[p.name for p in tmp_dir.iterdir()]}")
    if dest_dir.exists():
        shutil.rmtree(dest_dir)
    extracted.replace(dest_dir)
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return dest_dir


def _has_onnx_and_tokens(model_dir: Path) -> bool:
    if not model_dir.is_dir():
        return False
    has_onnx = any(model_dir.glob("*.onnx"))
    has_tokens = (model_dir / "tokens.txt").is_file()
    return has_onnx and has_tokens


def _has_asr_onnx(model_dir: Path) -> bool:
    if not model_dir.is_dir():
        return False
    return any(model_dir.glob("*.onnx")) and (model_dir / "tokens.txt").is_file()


def _download_artifact(key: str, staging: Path, models_dir: Path) -> Path:
    info = ARTIFACTS[key]
    kind = info.get("kind", "tar_tts")
    if kind == "single_onnx":
        dest_file = models_dir / info["target_file"]
        if not dest_file.is_file() or dest_file.stat().st_size < 1024 * 1024:
            tmp_f = staging / info["filename"]
            _download_file(info["url"], tmp_f)
            tmp_f.replace(dest_file)
        return dest_file

    target_dir = models_dir / info["target_dir"]
    ready = _has_asr_onnx(target_dir) if kind == "tar_asr" else _has_onnx_and_tokens(target_dir)
    if not ready:
        arc = staging / info["filename"]
        _download_file(info["url"], arc)
        target_dir = _extract_tar_bz2(arc, models_dir, info["target_dir"])
        if arc.exists():
            arc.unlink()
    # Official vits-melo-tts-zh_en archive ships model.int8.onnx as a 133-byte Git-LFS pointer;
    # resolve the real weights directly from HuggingFace if the extracted file is < 1 MB.
    if info["target_dir"] == "vits-melo-tts-zh_en":
        m_int8 = target_dir / "model.int8.onnx"
        if not m_int8.is_file() or m_int8.stat().st_size < 1024 * 1024:
            tmp_int8 = staging / "melotts_model.int8.onnx"
            _download_file("https://huggingface.co/csukuangfj/vits-melo-tts-zh_en/resolve/main/model.int8.onnx", tmp_int8)
            tmp_int8.replace(m_int8)
    return target_dir


def fetch_backend_models(backend: str = "all", models_dir: Path = SHERPA_MODELS_DIR) -> Dict[str, Path]:
    """Download and verify offline sherpa-onnx TTS, vocoder, and ASR models."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Path] = {}

    if backend in ("all", "matcha", "matcha_vocos", "vits", "vits_aishell3"):
        keys: List[str] = []
        if backend in ("all", "matcha", "matcha_vocos"):
            keys.extend(["matcha_archive", "vocos_file"])
        if backend in ("all", "vits", "vits_aishell3"):
            keys.append("vits_archive")
    elif backend == "phase3":
        keys = ["matcha_archive", "vocos_file", "vits_archive", *PHASE3_EXTRA_ARTIFACTS]
    elif backend in ARTIFACTS:
        keys = [backend]
    else:
        raise ValueError(f"Unknown backend '{backend}'")

    with TemporaryDirectory(dir=models_dir) as tmp_root:
        staging = Path(tmp_root)
        for key in keys:
            path = _download_artifact(key, staging, models_dir)
            if key == "matcha_archive":
                results["matcha_dir"] = path
            elif key == "vocos_file":
                results["vocos_path"] = path
            elif key == "vits_archive":
                results["vits_dir"] = path
            else:
                results[key] = path

    return results


def main(argv: List[str] | None = None) -> int:
    choices = ("matcha", "vits", "all", "phase3", *ARTIFACTS.keys())
    parser = argparse.ArgumentParser(description="Download offline Chinese sherpa-onnx TTS/ASR models for E module.")
    parser.add_argument("--backend", choices=choices, default="all")
    parser.add_argument("--models-dir", type=Path, default=SHERPA_MODELS_DIR)
    args = parser.parse_args(argv)

    paths = fetch_backend_models(backend=args.backend, models_dir=args.models_dir)
    for k, p in paths.items():
        print(f"就绪 {k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
