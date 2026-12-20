"""板端耗时测量：逐轮调用一次完整分析，给出 P50 / P90 与"是否在时限内返回"。

    # 用切好的 SeniorTalk 轮次（本地有 .cache 时）
    python -m b_module.tools.board_bench --emotion emotion2vec --deadline-ms 450

    # 用任意 16 kHz 单声道 wav
    python -m b_module.tools.board_bench --wavs a.wav b.wav --emotion none

首次调用包含模型加载，单独记为 ``load_ms``；随后逐条测的是"常驻进程里的单轮耗时"。
输出 ``results/stage2/board_bench.json``，并在 stdout 打印汇总。
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path
from typing import Any, Dict, List, Optional

from b_module import audio, paths
from b_module.paralinguistic import AudioReady
from b_module.paralinguistic.pipeline import analyze_turn

DEFAULT_MANIFEST = paths.CACHE_DIR / "datasets" / "SeniorTalk" / "turns" / "manifest.json"
DEFAULT_OUT = paths.RESULTS_DIR / "stage2" / "board_bench.json"


def _ready_from_manifest(turn: Dict[str, Any], index: int) -> AudioReady:
    return AudioReady(
        session_id="bench", turn_id=index + 1,
        audio_ref=paths.REPO_ROOT / turn["audio"], enhanced_audio_ref=None,
        sample_rate_hz=16_000, channels=1, encoding="pcm_s16le",
        start_audio_ms=0.0, end_audio_ms=float(turn["audio_duration_ms"]),
        status="ok", final_text="，".join(u["text"] for u in turn.get("utterances", [])),
        emitted_mono_ms=0,
    )


def _ready_from_wav(path: Path, index: int) -> AudioReady:
    samples, rate = audio.read_wav(path)
    if rate != 16_000:
        raise SystemExit(f"{path} 不是 16 kHz（{rate}），请先重采样")
    duration = len(samples) * 1000.0 / rate
    return AudioReady(
        session_id="bench", turn_id=index + 1, audio_ref=path, enhanced_audio_ref=None,
        sample_rate_hz=16_000, channels=1, encoding="pcm_s16le",
        start_audio_ms=0.0, end_audio_ms=duration, status="ok", final_text=None,
        emitted_mono_ms=0,
    )


def percentiles(values: List[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"mean": None, "p50": None, "p90": None, "max": None, "n": 0}
    ordered = sorted(values)
    size = len(ordered)
    middle = size // 2
    p50 = ordered[middle] if size % 2 else (ordered[middle - 1] + ordered[middle]) / 2
    p90 = ordered[max(0, math.ceil(0.9 * size) - 1)]
    return {
        "mean": round(statistics.mean(ordered), 1),
        "p50": round(p50, 1),
        "p90": round(p90, 1),
        "max": round(ordered[-1], 1),
        "n": size,
    }


def run(items: List[AudioReady], *, config: Dict[str, Any], backend: str, emotion: str,
        deadline_ms: float) -> Dict[str, Any]:
    import time

    load_ms = None
    turns: List[Dict[str, Any]] = []
    for index, ready in enumerate(items):
        started = time.perf_counter()
        result = analyze_turn(ready, config=config, backend=backend, emotion=emotion,
                              transcript_source="human")
        elapsed = (time.perf_counter() - started) * 1000.0
        if index == 0:
            load_ms = elapsed      # 首次调用含模型加载，单独记录
        turns.append({
            "turn": index + 1,
            "ms": round(elapsed, 1),
            "hint": result["payload"].get("interaction_hint"),
            "deadline_ok": elapsed <= deadline_ms,
        })

    measured = [row["ms"] for row in turns[1:]] or [row["ms"] for row in turns]
    stats = percentiles(measured)
    return {
        "schema_version": 1,
        "config": {"backend": backend, "emotion": emotion, "deadline_ms": deadline_ms},
        "turns": turns,
        "load_ms": None if load_ms is None else round(load_ms, 1),
        "stats_excluding_first": stats,
        "within_deadline": sum(1 for row in turns if row["deadline_ok"]),
        "note": "首次调用含模型加载；stats_excluding_first 是常驻进程里的单轮耗时；"
                "在树莓派上运行本脚本得到的数字才是板端耗时。",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.tools.board_bench")
    parser.add_argument("--wavs", nargs="*", type=Path, default=None)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--backend", choices=("energy", "silero"), default="energy")
    parser.add_argument("--emotion", choices=("none", "sensevoice", "emotion2vec"), default="none")
    parser.add_argument("--deadline-ms", type=float, default=450.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args(argv)

    if args.wavs:
        items = [_ready_from_wav(Path(p), i) for i, p in enumerate(args.wavs)]
    else:
        if not args.manifest.is_file():
            raise SystemExit(f"没有轮次清单 {args.manifest}；用 --wavs 指定 16 kHz wav，"
                             "或先跑 tools/prepare_seniortalk / 在板端放置素材")
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        turns = manifest.get("turns", [])
        if args.limit:
            turns = turns[: args.limit]
        items = [_ready_from_manifest(t, i) for i, t in enumerate(turns)]
    if not items:
        raise SystemExit("没有可测的轮次")

    config = paths.load_config(str(args.config) if args.config else
                               str(paths.PARALINGUISTIC_CONFIG_PATH))
    report = run(items, config=config, backend=args.backend, emotion=args.emotion,
                 deadline_ms=args.deadline_ms)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    s = report["stats_excluding_first"]
    print(f"轮数 {s['n']}  首次(含加载) {report['load_ms']} ms")
    print(f"单轮耗时 均值 {s['mean']} / P50 {s['p50']} / P90 {s['p90']} / 最大 {s['max']} ms")
    print(f"在 {args.deadline_ms:.0f} ms 内返回：{report['within_deadline']}/{len(report['turns'])}")
    print(f"已写出 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

