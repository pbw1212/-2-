"""下载并校验 主线 X-ASR Zipformer 和 CAM++ 权重。"""

import argparse
import hashlib
import shutil
import subprocess
import tarfile
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen


MODELS = Path(__file__).resolve().parent / "models"
ASR_MODEL = "sherpa-onnx-x-asr-160ms-streaming-zipformer-transducer-zh-en-int8-2026-06-05"
ASR_WEIGHTS = {
    "encoder.int8.onnx": "aad87c04ae3a6332f14560f602b830bafa669e6d8f0db9879debc7c5071765c8",
    "decoder.onnx": "fd2ac10c5936a1411f7a68e669e8cfec882b17791dd2ca44ab9baf69bb8ab855",
    "joiner.int8.onnx": "82e88dad29301e29144565cd3b7347fa163f07ddb30ea60346b7c4c536adf4ba",
}
CAM_MODEL = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
CAM_SHA256 = "e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25"
RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"


def matches(path: Path, expected: str) -> bool:
    if not path.is_file():
        return False
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest() == expected


def download(url: str, destination: Path) -> None:
    print(f"下载 {destination.name} …", flush=True)
    if shutil.which("curl"):
        res = subprocess.run(
            ["curl", "-fL", "--retry", "5", "--retry-delay", "2", "-C", "-", "-o", str(destination), url],
            check=False,
        )
        if res.returncode == 0 and destination.is_file() and destination.stat().st_size > 0:
            return
    with urlopen(url, timeout=180) as response, destination.open("wb") as file:
        shutil.copyfileobj(response, file)


def install_asr(staging: Path, destination: Path, model: str, weights: dict[str, str]) -> None:
    if all(matches(destination / name, digest) for name, digest in weights.items()):
        return
    archive_path = staging / f"{model}.tar.bz2"
    download(f"{RELEASES}/asr-models/{archive_path.name}", archive_path)
    pending = {f"{model}/{name}": name for name in weights}
    with tarfile.open(archive_path, "r|bz2") as archive:
        for member in archive:
            name = pending.pop(member.name, None)
            if name is None:
                continue
            if not member.isfile():
                raise ValueError(f"模型包中的文件格式有误：{name}")
            with archive.extractfile(member) as source, (staging / name).open("wb") as target:
                shutil.copyfileobj(source, target)
            if not matches(staging / name, weights[name]):
                raise ValueError(f"权重校验失败：{name}")
            if not pending:
                break
    if pending:
        raise ValueError(f"模型包缺少文件：{', '.join(pending.values())}")
    destination.mkdir(parents=True, exist_ok=True)
    for name in weights:
        (staging / name).replace(destination / name)


def main(*, stage2: bool = False) -> None:
    MODELS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".download-", dir=MODELS) as temporary:
        staging = Path(temporary)
        install_asr(staging, MODELS / "zipformer", ASR_MODEL, ASR_WEIGHTS)
        if not stage2 and not matches(MODELS / CAM_MODEL, CAM_SHA256):
            staged_model = staging / CAM_MODEL
            download(f"{RELEASES}/speaker-recongition-models/{CAM_MODEL}", staged_model)
            if not matches(staged_model, CAM_SHA256):
                raise ValueError(f"权重校验失败：{CAM_MODEL}")
            staged_model.replace(MODELS / CAM_MODEL)
    print("第二阶段 Zipformer 权重已就绪。" if stage2 else "Zipformer 和 CAM++ 权重已就绪。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage2", action="store_true", help="为第二阶段 A 准备 Zipformer")
    args = parser.parse_args()
    main(stage2=args.stage2)
