"""三个模型的冒烟测试（第二、三阶段环境自检）。

    python -m b_module.tools.smoke_models
    python -m b_module.tools.smoke_models --wav <16k 或任意采样率的 wav>

依次验证：SenseVoiceSmall（情感标签）、emotion2vec+ base（情感对照）、Silero VAD（分段）。
首次运行会自动从 ModelScope 下载权重，缓存目录由 MODELSCOPE_CACHE 指定。
注意：这里是**环境自检**，正式调用逻辑在 ``b_module.emotion`` / ``b_module.flow`` 里。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict

from b_module import audio, paths

TAG = re.compile(r"<\|([A-Z_]+)\|>")


def _load_16k(path: Path):
    samples, rate = audio.read_wav(path)
    if rate != 16_000:
        samples = audio.resample_linear(samples, rate, 16_000)
    return samples


def check_sensevoice(wav: Path) -> Dict[str, Any]:
    from funasr import AutoModel

    model = AutoModel(model="iic/SenseVoiceSmall", hub="ms", disable_update=True)
    result = model.generate(
        str(wav), language="zh", use_itn=True, batch_size_s=0, merge_vad=False,
    )[0]
    text = result.get("text") or ""
    tags = TAG.findall(text)
    return {
        "model": "iic/SenseVoiceSmall",
        "raw_text": text,
        "tags": tags,
        "emotion": next((t.lower() for t in tags if t in {"HAPPY", "SAD", "ANGRY", "NEUTRAL"}), "unknown"),
    }


def check_emotion2vec(wav: Path) -> Dict[str, Any]:
    from funasr import AutoModel

    model = AutoModel(model="iic/emotion2vec_plus_base", hub="ms", disable_update=True)
    result = model.generate(
        str(wav), granularity="utterance", extract_embedding=False,
    )[0]
    scores = result.get("scores") or []
    labels = result.get("labels") or []
    best = max(range(len(scores)), key=lambda i: scores[i]) if scores else None
    return {
        "model": "iic/emotion2vec_plus_base",
        "labels": list(labels),
        "scores": [round(float(s), 4) for s in scores],
        "top": labels[best] if best is not None else "unknown",
        "top_score": round(float(scores[best]), 4) if best is not None else None,
    }


def check_silero(wav: Path) -> Dict[str, Any]:
    import numpy as np
    import torch
    from silero_vad import get_speech_timestamps, load_silero_vad

    samples = _load_16k(wav)
    tensor = torch.from_numpy(np.asarray(samples, dtype=np.float32))
    stamps = get_speech_timestamps(tensor, load_silero_vad(), return_seconds=True,
                                   sampling_rate=16_000)
    return {
        "model": "silero-vad",
        "speech_regions": len(stamps),
        "regions": stamps[:5],
        "total_speech_s": round(sum(s["end"] - s["start"] for s in stamps), 3),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.tools.smoke_models")
    parser.add_argument("--wav", type=Path,
                        default=paths.REPO_ROOT / "a_module/examples/clinic/audio/dev_02-01.wav")
    parser.add_argument("--out", type=Path, default=None, help="把结果写成 JSON")
    args = parser.parse_args(argv)

    wav = args.wav.resolve()
    if not wav.is_file():
        print(f"找不到样例音频：{wav}", file=sys.stderr)
        return 1

    import funasr
    import modelscope
    import torch

    report: Dict[str, Any] = {
        "wav": str(wav),
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "funasr": funasr.__version__,
            "modelscope": modelscope.__version__,
        },
    }
    for name, fn in (("sensevoice", check_sensevoice),
                     ("emotion2vec", check_emotion2vec),
                     ("silero", check_silero)):
        try:
            report[name] = fn(wav)
        except Exception as exc:  # 自检要报全，不能一处失败就退出
            report[name] = {"error": f"{type(exc).__name__}: {exc}"}

    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    return 0 if all("error" not in report[k] for k in ("sensevoice", "emotion2vec", "silero")) else 2


if __name__ == "__main__":
    raise SystemExit(main())
