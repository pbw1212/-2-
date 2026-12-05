# -*- coding: utf-8 -*-
"""把第一阶段重建的整轮音频转成 A 风格的 TURN_AUDIO_READY 事件（第二、三阶段本地回放用）。

只读第一阶段产物：``.cache/wav/<case>__<fp>.wav`` + 同名 ``.json`` 元数据，
以及 A 的 ``examples/clinic/cases.json`` 里的原始文本（只用来当转写参考）。
产物写到 ``results/stage2/demo_events/``，**不修改**任何已有数据。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(r"D:\projects\-2-")
sys.path.insert(0, str(ROOT))

from b_module import audio, dataset, paths  # noqa: E402

CASES = ("dev_01", "dev_02", "dev_03")
OUT = ROOT / "b_module" / "results" / "stage2" / "demo_events"
A_CASES = paths.REPO_ROOT / "a_module/examples/clinic/cases.json"


def newest_case_audio(case_id: str) -> tuple[Path, dict]:
    metas = sorted((paths.CACHE_DIR / "wav").glob(f"{case_id}__*.json"))
    if not metas:
        raise SystemExit(f"缺少 {case_id} 的重建音频，请先跑 python -m b_module annotate")
    meta = json.loads(metas[-1].read_text(encoding="utf-8"))
    wav = metas[-1].with_suffix(".wav")
    if not wav.is_file():
        raise SystemExit(f"缺少 {wav}")
    return wav, meta


def source_texts() -> dict[str, str]:
    """A 的案例原文（按 case id），用作语速口径的参考转写。"""
    data = json.loads(A_CASES.read_text(encoding="utf-8"))
    return {item["id"]: "，".join(item["parts"]) for item in data}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    specs = {spec.case_id: spec for spec in dataset.load_cases()}
    texts = source_texts()
    for case_id in CASES:
        if case_id not in specs:
            print(f"跳过 {case_id}：清单里没有", file=sys.stderr)
            continue
        spec = specs[case_id]
        wav, meta = newest_case_audio(case_id)
        samples, rate = audio.read_wav(wav)
        if rate != 16000:
            samples = audio.resample_linear(samples, rate, 16000)
        pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
        pcm_path = OUT / f"{case_id}.pcm"
        pcm_path.write_bytes(pcm.tobytes())

        event = {
            "schema_version": 1,
            "event": "TURN_AUDIO_READY",
            "session_id": "demo-stage2",
            "turn_id": 1,
            "emitted_mono_ms": 1000,
            "payload": {
                # 用相对仓库根的路径，换机器也能复跑（A 的真实事件是绝对路径，两者都支持）
                "audio_ref": pcm_path.relative_to(ROOT).as_posix(),
                "sample_rate_hz": 16000,
                "channels": 1,
                "encoding": "pcm_s16le",
                "start_audio_ms": 0.0,
                "end_audio_ms": round(len(samples) * 1000.0 / 16000, 3),
                "status": "ok",
                "final_text": texts.get(case_id),
            },
        }
        (OUT / f"{case_id}.json").write_text(
            json.dumps(event, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"{case_id}: {len(samples) * 1000 / 16000:.0f} ms, "
              f"设计停顿 {meta['pause_ms']:.0f} ms, 分组 {spec.group}, 题型 {spec.question_type}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
