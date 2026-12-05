"""批量回放：一次加载模型，跑完清单里的所有用例。

CLI ``analyze`` 每次起进程都要重载模型（约 16 s），只适合单条复跑；
批量对照用本工具：

    python -m b_module.tools.run_batch --emotion emotion2vec

产物 ``results/stage2/all_turns.json``：``turns``（每条 PARALINGUISTIC_RESULT）、
``cases``（case_id → 是否"应该拆问"）、``meta``（模型与后端版本）。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

from b_module import paths
from b_module.flow.annotate import load_references
from b_module.paralinguistic import AudioReady
from b_module.paralinguistic.pipeline import analyze_turn
from b_module.tools import audio_cache

OUT = paths.RESULTS_DIR / "stage2" / "all_turns.json"
A_CASES = paths.REPO_ROOT / "a_module/examples/clinic/cases.json"


def _source_texts() -> dict[str, str]:
    """A 的案例原文，用作语速口径的参考转写（detail 里标 transcript_source=human）。"""
    if not A_CASES.is_file():
        return {}
    data = json.loads(A_CASES.read_text(encoding="utf-8"))
    return {item["id"]: "，".join(item["parts"]) for item in data}


def _ready(case: Dict[str, Any], turn_id: int, transcript: str | None) -> AudioReady:
    wav = Path(case["audio"])
    if not wav.is_absolute():
        wav = paths.REPO_ROOT / wav
    pcm_path, duration = audio_cache.prepare(case["case_id"], wav)
    return AudioReady(
        session_id="batch-stage2",
        turn_id=turn_id,
        audio_ref=pcm_path,
        enhanced_audio_ref=None,
        sample_rate_hz=audio_cache.SAMPLE_RATE_HZ,
        channels=1,
        encoding="pcm_s16le",
        start_audio_ms=0.0,
        end_audio_ms=duration,
        status="ok",
        final_text=transcript,
        emitted_mono_ms=0,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.tools.run_batch")
    parser.add_argument("--emotion", choices=("sensevoice", "emotion2vec", "none"),
                        default="emotion2vec")
    parser.add_argument("--backend", choices=("energy", "silero"), default="energy")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用）")
    args = parser.parse_args(argv)

    config = paths.load_paralinguistic_config()
    references = load_references()
    cases = references["cases"]
    if args.limit:
        cases = cases[: args.limit]

    turns: List[Dict[str, Any]] = []
    needs_split: Dict[str, bool] = {}
    texts = _source_texts()
    split_ms = float(config["advisory"]["split_pause_ms"])
    started = time.perf_counter()
    for index, case in enumerate(cases, start=1):
        # "应该拆问"以设计停顿是否达到阈值为准（不是以检测结果为准，避免自证）
        needs_split[case["case_id"]] = float(case.get("designed_pause_ms") or 0) >= split_ms
        transcript = texts.get(case["case_id"])
        ready = _ready(case, index, transcript)
        try:
            event = analyze_turn(ready, config=config, backend=args.backend,
                                 emotion=args.emotion,
                                 transcript_source="human" if transcript else "asr")
        except (ValueError, RuntimeError) as exc:
            print(f"跳过 {case['case_id']}：{exc}", file=sys.stderr)
            continue
        detail = event["payload"].get("detail")
        if isinstance(detail, dict):
            detail["case_id"] = case["case_id"]
        turns.append(event)

    elapsed = (time.perf_counter() - started) * 1000.0
    payload = {
        "turns": turns,
        "cases": needs_split,
        "meta": {
            "backend": args.backend,
            "emotion": args.emotion,
            "cases": len(turns),
            "elapsed_ms": round(elapsed, 1),
            "per_turn_ms": round(elapsed / len(turns), 1) if turns else None,
            "reference_source": references.get("source"),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    print(f"写出 {args.out}：{len(turns)} 条，总耗时 {elapsed:.0f} ms，"
          f"单轮 {payload['meta']['per_turn_ms']} ms")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
