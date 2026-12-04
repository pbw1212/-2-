"""Download and extract offline Chinese TTS models (Matcha+Vocos and VITS) for E-module."""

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
    },
    "vocos_file": {
        "url": f"{RELEASES_BASE}/vocoder-models/vocos-22khz-univ.onnx",
        "filename": "vocos-22khz-univ.onnx",
        "target_file": "vocos-22khz-univ.onnx",
    },
    "vits_archive": {
        "url": f"{RELEASES_BASE}/tts-models/vits-icefall-zh-aishell3.tar.bz2",
        "filename": "vits-icefall-zh-aishell3.tar.bz2",
        "target_dir": "vits-icefall-zh-aishell3",
    },
}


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


def fetch_backend_models(backend: str = "all", models_dir: Path = SHERPA_MODELS_DIR) -> Dict[str, Path]:
    """Download and verify offline sherpa-onnx TTS models."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    results: Dict[str, Path] = {}

    need_matcha = backend in ("all", "matcha", "matcha_vocos")
    need_vits = backend in ("all", "vits", "vits_aishell3")
    if not (need_matcha or need_vits):
        raise ValueError(f"Unknown backend '{backend}', expected matcha|vits|all")

    with TemporaryDirectory(dir=models_dir) as tmp_root:
        staging = Path(tmp_root)

        if need_matcha:
            m_info = ARTIFACTS["matcha_archive"]
            m_dir = models_dir / m_info["target_dir"]
            if not _has_onnx_and_tokens(m_dir):
                arc = staging / m_info["filename"]
                _download_file(m_info["url"], arc)
                m_dir = _extract_tar_bz2(arc, models_dir, m_info["target_dir"])
            results["matcha_dir"] = m_dir

            v_info = ARTIFACTS["vocos_file"]
            vocos_path = models_dir / v_info["target_file"]
            if not vocos_path.is_file() or vocos_path.stat().st_size < 1024 * 1024:
                tmp_voc = staging / v_info["filename"]
                _download_file(v_info["url"], tmp_voc)
                tmp_voc.replace(vocos_path)
            results["vocos_path"] = vocos_path

        if need_vits:
            vits_info = ARTIFACTS["vits_archive"]
            vits_dir = models_dir / vits_info["target_dir"]
            if not _has_onnx_and_tokens(vits_dir):
                arc = staging / vits_info["filename"]
                _download_file(vits_info["url"], arc)
                vits_dir = _extract_tar_bz2(arc, models_dir, vits_info["target_dir"])
            results["vits_dir"] = vits_dir

    return results


def main(argv: List[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download offline Chinese sherpa-onnx TTS models for E module.")
    parser.add_argument("--backend", choices=("matcha", "vits", "all"), default="all")
    parser.add_argument("--models-dir", type=Path, default=SHERPA_MODELS_DIR)
    args = parser.parse_args(argv)

    paths = fetch_backend_models(backend=args.backend, models_dir=args.models_dir)
    for k, p in paths.items():
        print(f"就绪 {k}: {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
