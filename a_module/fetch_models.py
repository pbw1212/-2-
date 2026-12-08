"""下载并校验 Zipformer、CAM++ 和可选的第二阶段前端权重。"""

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
COMPACT_MODEL = "sherpa-onnx-streaming-zipformer-small-bilingual-zh-en-2023-02-16"
COMPACT_WEIGHTS = {
    "encoder-epoch-99-avg-1.int8.onnx": "db6f51551762e40e549166fe041ea3e45464370b595e9ad23f06478ec3794fbb",
    "decoder-epoch-99-avg-1.onnx": "89be509a83175261695bdef5fd1c7b9ab1129a663d1284e7ba9f8507b21e0906",
    "joiner-epoch-99-avg-1.int8.onnx": "bdda356d6f9b8c2d7cee9ee0e26075fa537490f7fd06520be408d287073667b9",
    "tokens.txt": "a8e0e4ec53810e433789b54a5c0134a7eaa2ffca595a6334d54c00da858841d3",
}
CAM_MODEL = "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
CAM_SHA256 = "e6af4d4c444f3dab01d991bb9b7d5af98eb979e329f6c8880a19d5553561ed25"
RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
GTCRN_SHA256 = "e77603ac0c23dac3227dd2d7135b3a585cbee2679048aecfa886657d3ae1b534"
KWS_MODEL = "sherpa-onnx-kws-zipformer-wenetspeech-3.3M-2024-01-01"
KWS_ARCHIVE_SHA256 = "b2f7c89690dc8ce4c6ed6afeab7cd800c36ad1421fb6b6302b4a4b194cf7f35f"
KWS_WEIGHTS = {
    "encoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx": "dd784973fc9d2fabb3b800d6dcd20fc3b0ca84f8e2415afe54b032878e447f4d",
    "decoder-epoch-12-avg-2-chunk-16-left-64.int8.onnx": "ed83454004d5bd16d831eaf00adcd181ed7734886aab6ef440f3ffa5aa3cfe3b",
    "joiner-epoch-12-avg-2-chunk-16-left-64.int8.onnx": "f79760052b87239e325f0567c752ad3130b30d92effb847d4307743c20c59a24",
    "tokens.txt": "72316508d9119696145abc6f1f8cdc46287535c34e5ce7e595f845cb1499cf2e",
}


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


def install_stage2_frontend(staging: Path) -> None:
    destination = MODELS / "stage2"
    destination.mkdir(exist_ok=True)
    gtcrn = destination / "gtcrn_simple.onnx"
    if not matches(gtcrn, GTCRN_SHA256):
        incoming = staging / gtcrn.name
        download(f"{RELEASES}/speech-enhancement-models/{gtcrn.name}", incoming)
        if not matches(incoming, GTCRN_SHA256):
            raise ValueError("GTCRN 权重校验失败")
        incoming.replace(gtcrn)

    kws = destination / "kws"
    if all(matches(kws / name, digest) for name, digest in KWS_WEIGHTS.items()):
        return
    kws.mkdir(exist_ok=True)
    incoming = staging / f"{KWS_MODEL}.tar.bz2"
    download(f"{RELEASES}/kws-models/{incoming.name}", incoming)
    if not matches(incoming, KWS_ARCHIVE_SHA256):
        raise ValueError("KWS 下载包校验失败")
    with tarfile.open(incoming, "r:bz2") as archive:
        for name, digest in KWS_WEIGHTS.items():
            member = archive.getmember(f"{KWS_MODEL}/{name}")
            if not member.isfile():
                raise ValueError(f"KWS 模型包文件格式有误 {name}")
            with archive.extractfile(member) as source, (staging / name).open("wb") as target:
                shutil.copyfileobj(source, target)
            if not matches(staging / name, digest):
                raise ValueError(f"KWS 权重校验失败 {name}")
    for name in KWS_WEIGHTS:
        (staging / name).replace(kws / name)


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


def main(*, stage2: bool = False, stage2_frontend: bool = False, stage2_compact: bool = False) -> None:
    second_stage = stage2 or stage2_frontend
    MODELS.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".download-", dir=MODELS) as temporary:
        staging = Path(temporary)
        if stage2_compact:
            install_asr(staging, MODELS / "zipformer-compact", COMPACT_MODEL, COMPACT_WEIGHTS)
            print("第二阶段轻量 Zipformer 权重已就绪。")
            return
        install_asr(staging, MODELS / "zipformer", ASR_MODEL, ASR_WEIGHTS)
        if not second_stage and not matches(MODELS / CAM_MODEL, CAM_SHA256):
            staged_model = staging / CAM_MODEL
            download(f"{RELEASES}/speaker-recongition-models/{CAM_MODEL}", staged_model)
            if not matches(staged_model, CAM_SHA256):
                raise ValueError(f"权重校验失败：{CAM_MODEL}")
            staged_model.replace(MODELS / CAM_MODEL)
        if stage2_frontend:
            install_stage2_frontend(staging)
    print("第二阶段 Zipformer 权重已就绪。" if second_stage else "Zipformer 和 CAM++ 权重已就绪。")
    if stage2_frontend:
        print("第二阶段 GTCRN 和 KWS 权重已就绪。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage2", action="store_true", help="为第二阶段 A 准备 Zipformer")
    parser.add_argument("--stage2-frontend", action="store_true", help="为第二阶段 A 准备 Zipformer、GTCRN 和独立中文 KWS")
    parser.add_argument("--stage2-compact", action="store_true", help="为第二阶段 A 准备轻量 Zipformer")
    args = parser.parse_args()
    if args.stage2_compact and (args.stage2 or args.stage2_frontend):
        parser.error("--stage2-compact 须单独使用")
    main(stage2=args.stage2, stage2_frontend=args.stage2_frontend, stage2_compact=args.stage2_compact)
