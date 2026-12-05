"""T11：把 ESD 中文子集整理成评测清单（按说话人分开发/测试）。

ESD 目录结构：``Emotion Speech Dataset/<speaker>/<Emotion>/*.wav``，
中文说话人是 0011–0020；五类情感 Angry/Happy/Neutral/Sad/Surprise。

映射到我们的四类 + unknown：``Surprise → unknown``（接口只有四类，不硬凑）。

清单只记元数据（路径、说话人、情感、时长），音频留在原处；
评测时才按需读 16 kHz（ESD 是 44.1 kHz，运行时重采样）。
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any, Dict, List

from b_module import audio, paths

ESD_ROOT = paths.CACHE_DIR / "datasets" / "ESD" / "extracted" / "Emotion Speech Dataset"
OUT = paths.RESULTS_DIR / "stage2" / "esd_manifest.json"

CHINESE_SPEAKERS = tuple(f"{n:04d}" for n in range(11, 21))
DEV_SPEAKERS = CHINESE_SPEAKERS[:5]   # 0011–0015：留作开发（调阈值用）
TEST_SPEAKERS = CHINESE_SPEAKERS[5:]  # 0016–0020：只用于报告

EMOTION_MAP = {
    "Angry": "angry",
    "Happy": "happy",
    "Neutral": "neutral",
    "Sad": "sad",
    "Surprise": "unknown",
}


def scan(root: Path, speakers, per_emotion: int, seed: int) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for speaker in speakers:
        speaker_dir = root / speaker
        if not speaker_dir.is_dir():  # 允许只解出部分说话人
            continue
        for emotion_dir in sorted(speaker_dir.iterdir()):
            if not emotion_dir.is_dir():
                continue
            gold = EMOTION_MAP.get(emotion_dir.name)
            if gold is None:
                continue
            files = sorted(emotion_dir.glob("*.wav"))
            picked = rng.sample(files, min(per_emotion, len(files)))
            for wav in sorted(picked):
                rows.append({
                    "utt_id": wav.stem,
                    "speaker": speaker,
                    "gold_emotion": gold,
                    "esd_emotion": emotion_dir.name,
                    "audio": str(wav.relative_to(paths.REPO_ROOT).as_posix())
                    if wav.is_relative_to(paths.REPO_ROOT) else str(wav),
                })
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.tools.prepare_esd")
    parser.add_argument("--root", type=Path, default=ESD_ROOT)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--per-emotion", type=int, default=20,
                        help="每个说话人每类抽多少条（0 = 全量，1750 条/说话人）")
    parser.add_argument("--seed", type=int, default=20261203)
    args = parser.parse_args(argv)

    if not args.root.is_dir():
        raise SystemExit(f"找不到 ESD 解包目录 {args.root}")

    per = args.per_emotion or 350
    dev = scan(args.root, DEV_SPEAKERS, per, args.seed)
    test = scan(args.root, TEST_SPEAKERS, per, args.seed)
    payload = {
        "schema_version": 1,
        "source": "ESD 中文子集（Emotion Speech Dataset，44.1 kHz）",
        "note": "Surprise 映射为 unknown；开发/测试按说话人分开",
        "dev_speakers": list(DEV_SPEAKERS),
        "test_speakers": list(TEST_SPEAKERS),
        "dev": dev,
        "test": test,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"写出 {args.out}")
    print(f"开发 {len(dev)} 条（{DEV_SPEAKERS}），测试 {len(test)} 条（{TEST_SPEAKERS}）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
