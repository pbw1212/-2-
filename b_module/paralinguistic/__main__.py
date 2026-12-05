"""一轮分析的命令行入口。

    # 有 A 的事件（TURN_AUDIO_READY 那行 JSON）时
    python -m b_module.paralinguistic analyze --event turn3.json --transcript "我这几天有点咳嗽"

    # 只有无头 PCM 时（--end-ms 必填，用于校验采样数）
    python -m b_module.paralinguistic analyze --audio turn3.pcm --end-ms 4200

stdout 只输出一行 ``PARALINGUISTIC_RESULT``；摘要与告警走 stderr，方便直接管道给 C。
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional

from .. import paths
from .pipeline import EMOTIONS, analyze_turn
from .protocol import AudioReady, parse_audio_ready

EXIT_OK = 0
EXIT_INPUT = 1
EXIT_ANALYSIS = 2


def _read_event(path: Path) -> AudioReady:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"读不了事件文件 {path}：{exc}") from exc
    return parse_audio_ready(data)


def _ready_from_cli(args: argparse.Namespace) -> AudioReady:
    if args.end_ms is None:
        raise ValueError("用 --audio 时必须给 --end-ms（用于校验采样数）")
    pcm = Path(args.audio)
    if not pcm.is_file():
        raise ValueError(f"找不到音频文件 {pcm}")
    return AudioReady(
        session_id=args.session or "cli",
        turn_id=args.turn or 1,
        audio_ref=pcm,
        enhanced_audio_ref=None,
        sample_rate_hz=16000,
        channels=1,
        encoding="pcm_s16le",
        start_audio_ms=float(args.start_ms or 0.0),
        end_audio_ms=float(args.end_ms),
        status="ok",
        final_text=args.transcript,
        emitted_mono_ms=0,
    )


def _summary(result: Dict[str, Any], elapsed_ms: float, audio_duration_ms: float) -> str:
    p = result["payload"]
    parts = [f"status={p['status']}"]
    if "speech_ms" in p:
        parts.append(f"有声 {p['speech_ms']:.0f} ms")
    if "pause_ms_max" in p:
        parts.append(f"最长停顿 {p['pause_ms_max']:.0f} ms")
    if "speech_rate_chars_per_s" in p:
        parts.append(f"语速 {p['speech_rate_chars_per_s']:.1f} 字/秒")
    if "emotion" in p:
        emo = p["emotion"]
        score = f"{emo['score']:.2f}" if "score" in emo else "—"
        parts.append(f"情感 {emo['label']}({score})")
    if "interaction_hint" in p:
        parts.append(f"提示 {p['interaction_hint']}")
    return (f"{' | '.join(parts)}   "
            f"[音频 {audio_duration_ms:.0f} ms, 耗时 {elapsed_ms:.0f} ms]")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m b_module.paralinguistic")
    sub = parser.add_subparsers(dest="command", required=True)

    ana = sub.add_parser("analyze", help="分析一轮音频，输出 PARALINGUISTIC_RESULT")
    ana.add_argument("--event", type=Path, help="A 的 TURN_AUDIO_READY 事件 JSON")
    ana.add_argument("--audio", help="无头 16 bit PCM 文件")
    ana.add_argument("--end-ms", type=float, help="该轮结束位置（毫秒）")
    ana.add_argument("--start-ms", type=float, default=0.0)
    ana.add_argument("--session", default=None)
    ana.add_argument("--turn", type=int, default=None)
    ana.add_argument("--transcript", default=None, help="本轮转写；缺省时用事件里的 final_text")
    ana.add_argument("--transcript-source", choices=("asr", "human"), default="asr")
    ana.add_argument("--backend", choices=("energy", "silero"), default="energy")
    ana.add_argument("--emotion", choices=EMOTIONS, default="none")
    ana.add_argument("--audio-variant", choices=("original", "enhanced"), default="original")
    ana.add_argument("--config", type=Path, default=None)
    ana.add_argument("--out", type=Path, default=None, help="追加写入 JSONL")
    ana.add_argument("--deadline-ms", type=float, default=450.0,
                     help="超过该耗时在 stderr 告警（第三阶段按板端实测调整，暂定 450 ms）")
    ana.add_argument("--print-release", action="store_true",
                     help="额外输出一行 op=release_audio（本地联调用）")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.event is None and not args.audio:
        print("错误：要么给 --event，要么给 --audio", file=sys.stderr)
        return EXIT_INPUT

    config = paths.load_config(str(args.config) if args.config else
                               str(paths.PARALINGUISTIC_CONFIG_PATH))
    try:
        ready = _read_event(args.event) if args.event else _ready_from_cli(args)
    except (ValueError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return EXIT_INPUT

    started = time.perf_counter()
    try:
        result = analyze_turn(
            ready, config=config, backend=args.backend, emotion=args.emotion,
            transcript=args.transcript, transcript_source=args.transcript_source,
            audio_variant=args.audio_variant,
        )
    except ValueError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return EXIT_INPUT
    except RuntimeError as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return EXIT_ANALYSIS
    elapsed_ms = (time.perf_counter() - started) * 1000.0

    detail = result["payload"].get("detail")
    if isinstance(detail, dict):
        detail["process_ms"] = round(elapsed_ms, 1)
        detail["deadline_ok"] = elapsed_ms <= args.deadline_ms

    line = json.dumps(result, ensure_ascii=False)
    print(line)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    if args.print_release:
        print(json.dumps(ready.release_request(), ensure_ascii=False))

    print(_summary(result, elapsed_ms, ready.duration_ms), file=sys.stderr)
    if elapsed_ms > args.deadline_ms:
        print(f"告警：本轮耗时 {elapsed_ms:.0f} ms 超过 {args.deadline_ms:.0f} ms",
              file=sys.stderr)
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
