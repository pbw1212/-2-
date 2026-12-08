"""Standalone A-stage2 capture, replay and JSONL service."""

from __future__ import annotations

import argparse
import base64
from contextlib import ExitStack
from datetime import date
import json
import math
from pathlib import Path
from queue import Empty, Queue
import sys
from tempfile import TemporaryDirectory
from threading import Thread
import wave

import numpy as np
import soundfile as sf

from b_module import paths, protocol

from .capture import (
    FRAME_MS, CaptureFailure, CaptureFormat, discard_pending, open_input, pcm16, read_input, wav_blocks,
)
from .frontend import ArrayConfig, FrontendConfig, Gtcrn
from .runtime import Stage2A
from .turn_audio import TurnAudioStore
from .wake import KeywordSpotterWake, TranscriptionWake


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="A 模块第二阶段离线语音入口")
    parser.add_argument("--device", help="采集设备编号或名称")
    parser.add_argument("--rate", type=int, help="原生采样率。麦克风默认 16000，回放默认按 WAV")
    parser.add_argument("--channels", type=int, help="原生通道数。麦克风默认 1，回放默认按 WAV")
    parser.add_argument("--reference-channel", type=int, default=0, help="单路基准，编号从 0 开始")
    parser.add_argument("--array", type=Path, help="实测通道和麦克风平面坐标的 JSON")
    parser.add_argument("--locate", action="store_true")
    parser.add_argument("--beamform", action="store_true")
    parser.add_argument("--fixed-angle", type=float, help="波束固定转向角度")
    parser.add_argument("--direction-dbfs", type=float, default=-45.0)
    parser.add_argument("--direction-interval-ms", type=int, default=100)
    parser.add_argument("--gtcrn", type=Path, help="带 sherpa-onnx 元数据的 GTCRN ONNX")
    parser.add_argument("--single-channel", action="store_true", help="用选定声道旁路阵列处理和 GTCRN")
    parser.add_argument("--asr-model", type=Path)
    parser.add_argument("--asr-variant", choices=("x-asr", "compact"), default="x-asr")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--wake-word", default="你好助手")
    parser.add_argument("--kws", type=Path, help="WenetSpeech INT8 KWS 权重目录")
    parser.add_argument("--keywords", type=Path, help="对应 KWS 模型的音素词表文件")
    parser.add_argument("--vad-dbfs", type=float, default=-45.0)
    parser.add_argument("--endpoint", default="adaptive_question")
    parser.add_argument("--endpoint-config", type=Path)
    parser.add_argument("--hotwords", type=Path, help="按期望字段选用的转写热词")
    parser.add_argument("--trace-ticks", action="store_true")
    parser.add_argument("--log", type=Path, help="另存本机 JSONL 日志，省略本地音频引用")

    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("devices", help="列出音频设备")
    record = commands.add_parser("capture", help="保留原始多通道录音和逐路统计")
    record.add_argument("output", type=Path)
    record.add_argument("--seconds", required=True, type=float)

    replay = commands.add_parser("replay", help="用真实 WAV 和模拟 C/E 控制复现连续轮")
    replay.add_argument("wavs", nargs="+", type=Path)
    replay.add_argument("--wake-wav", type=Path, help="用同一原生格式的唤醒录音开始会话")
    replay.add_argument("--tail-ms", type=int, default=0, help="模拟静音补帧长度")
    replay.add_argument("--question-types", nargs="+", choices=("open", "targeted", "yes_no"))

    mic = commands.add_parser("mic", help="真实 A 麦克风与唤醒检查，C/E 门控为模拟")
    mic.add_argument("--turns", type=int, default=2)
    mic.add_argument("--standby-seconds", type=float, default=30.0)
    mic.add_argument("--question-types", nargs="+", choices=("open", "targeted", "yes_no"))

    service = commands.add_parser("serve", help="接收 C/E 事件与 PCM，输出最终转写和本地轮次音频")
    service.add_argument("--capture", action="store_true", help="直接由 A 读取麦克风")
    service.add_argument("--audio-ttl-seconds", type=float, default=60.0)

    compare = commands.add_parser("evaluate", help="回放四类 A 模块对照实验")
    compare.add_argument("kind", choices=("direction", "frontend", "wake", "endpoint"))
    compare.add_argument("manifest", type=Path)
    compare.add_argument("--tail-ms", type=int, default=0)
    return parser


def capture_format(args, wav: Path | None = None) -> CaptureFormat:
    info = sf.info(wav) if wav is not None else None
    rate = args.rate if args.rate is not None else (info.samplerate if info is not None else 16000)
    channels = args.channels if args.channels is not None else (info.channels if info is not None else 1)
    return CaptureFormat(rate, channels)


def frontend_config(args) -> FrontendConfig:
    if args.single_channel:
        return FrontendConfig(reference_channel=args.reference_channel)
    return FrontendConfig(
        reference_channel=args.reference_channel,
        array=ArrayConfig.read(args.array) if args.array else None,
        locate=args.locate,
        beamform=args.beamform,
        fixed_angle=args.fixed_angle,
        direction_dbfs=args.direction_dbfs,
        direction_interval_ms=args.direction_interval_ms,
    )


def key_from(control: dict) -> tuple[str, int] | None:
    session_id, turn_id = control.get("session_id"), control.get("turn_id")
    if session_id is None and turn_id is None:
        return None
    if not isinstance(session_id, str) or not session_id or type(turn_id) is not int or turn_id < 1:
        raise ValueError("业务帧须标注当前会话和正整数轮次")
    return session_id, turn_id


def dispatch(app: Stage2A, store: TurnAudioStore, message: dict, *, live: bool) -> list[dict]:
    if not isinstance(message, dict):
        raise ValueError("控制行须为 JSON 对象")
    if "event" in message:
        return app.handle_event(message)
    action = message.get("op")
    if action == "end_session":
        app.end_session(message["session_id"])
        return []
    if action == "release_audio":
        key = key_from(message)
        if key is None:
            raise ValueError("音频回执须指定会话与轮次")
        store.release(key, message["consumer"])
        return []
    if not live and action == "pcm":
        data = base64.b64decode(message["data"], validate=True)
        frame = app.capture_format.decode(data)
        app.capture_format.check_block(frame)
        return app.push_audio(frame, key=key_from(message))
    if not live and action == "eof":
        return app.finish_input(key=key_from(message))
    if not live and action == "capture_error":
        key = key_from(message)
        if key != app.active_turn:
            return []
        error = str(message.get("error_code") or "input_device")
        return app.capture_failed(error, OSError("采集端报告错误"))
    raise ValueError(f"未知的 A 控制操作 {action!r}")


def handle_line(app: Stage2A, store: TurnAudioStore, line: str, emit, *, live: bool) -> None:
    try:
        message = json.loads(line)
        events = dispatch(app, store, message, live=live)
    except (KeyError, TypeError, ValueError) as exc:
        emit({"type": "diagnostic", "error_code": "invalid_control", "message": str(exc)})
        return
    for event in events:
        emit(event)


def serve(app: Stage2A, store: TurnAudioStore, args, device, emit) -> int:
    fmt = app.capture_format
    ready = {
        "type": "ready", "capture_source": "microphone" if args.capture else "pcm_pipe",
        "sample_rate_hz": fmt.sample_rate, "channels": fmt.channels, "encoding": "pcm_s16le",
        "frame_ms": FRAME_MS,
    }
    if not args.capture:
        emit(ready)
        for line in sys.stdin:
            handle_line(app, store, line, emit, live=False)
        return 0

    controls: Queue[str | None] = Queue(maxsize=128)

    def read_controls() -> None:
        for line in sys.stdin:
            controls.put(line)
        controls.put(None)

    with open_input(fmt, device) as stream:
        emit(ready)
        Thread(target=read_controls, daemon=True).start()

        while True:
            previous_key = app.active_turn
            previous_session = app.session_id
            while True:
                try:
                    line = controls.get_nowait()
                except Empty:
                    break
                if line is None:
                    return 0
                handle_line(app, store, line, emit, live=True)
            key = app.active_turn
            try:
                if key != previous_key or app.session_id != previous_session:
                    discard_pending(stream)
                # Continue draining the device even while E has closed the business gate.
                samples = read_input(stream, fmt)
            except CaptureFailure as exc:
                for event in app.capture_failed(exc.code, exc):
                    emit(event)
                if exc.code == "input_overflow":
                    continue
                return 1
            for event in app.push_audio(samples, key=key):
                emit(event)


def simulate_gate(app: Stage2A, turn_id: int, question_type: str, reference_date: str, emit) -> tuple[str, int]:
    if app.session_id is None:
        raise RuntimeError("联调用例尚未建立会话")
    key = app.session_id, turn_id
    context = protocol.make_event("TURN_CONTEXT", *key, {
        "dialog_phase": "confirming" if question_type == "yes_no" else "collecting",
        "question_type": question_type,
        "expected_slots": [],
        "expected_slot": None,
        "reference_date": reference_date,
    })
    gate = protocol.make_event("LISTEN_START", *key, {"mic_buffer_flushed": True})
    for control in (context, gate):
        emit({"type": "test_input", "source": "simulated_C_E", "event": control})
        for event in app.handle_event(control):
            emit(event)
    if app.active_turn != key:
        raise RuntimeError("模拟 C/E 门控未能打开 A")
    return key


def replay(app: Stage2A, args, emit) -> int:
    fmt = app.capture_format
    emit({
        "type": "run", "capture_source": "wav_replay", "gate_source": "simulated_C_E",
        "tail_padding_ms": args.tail_ms, "sample_rate_hz": fmt.sample_rate, "channels": fmt.channels,
    })
    if args.wake_wav is not None:
        for samples in wav_blocks(args.wake_wav, fmt):
            for event in app.push_audio(samples):
                emit(event)
            if app.session_id is not None:
                break
        if app.session_id is None:
            for event in app.finish_input():
                emit(event)
        if app.session_id is None:
            emit({"type": "diagnostic", "error_code": "wake_missed"})
            return 1
    else:
        app.begin_session()

    reference_date = date.today().isoformat()
    padding_samples = fmt.sample_rate * args.tail_ms // 1000
    question_types = args.question_types or ["open"] * len(args.wavs)
    successful = True

    def emit_turn(events: list[dict]) -> None:
        nonlocal successful
        for event in events:
            if event.get("event") == "ASR_FINAL" and event["payload"]["status"] == "error":
                successful = False
            emit(event)

    for number, (wav_path, question_type) in enumerate(zip(args.wavs, question_types), 1):
        key = simulate_gate(app, number, question_type, reference_date, emit)
        for samples in wav_blocks(wav_path, fmt):
            emit_turn(app.push_audio(samples, key=key))
            if app.active_turn is None:
                break
        remaining = padding_samples
        while app.active_turn == key and remaining:
            size = min(remaining, fmt.block_samples)
            remaining -= size
            emit_turn(app.push_audio(np.zeros((size, fmt.channels), np.float32), key=key))
        emit_turn(app.finish_input(key=key))
    app.end_session(app.session_id)
    return 0 if successful else 1


def microphone(app: Stage2A, args, device, emit) -> int:
    fmt = app.capture_format
    emit({"type": "run", "capture_source": "microphone", "gate_source": "simulated_C_E",
          "sample_rate_hz": fmt.sample_rate, "channels": fmt.channels})
    with open_input(fmt, device) as stream:
        try:
            for _ in range(math.ceil(args.standby_seconds * 1000 / FRAME_MS)):
                for event in app.push_audio(read_input(stream, fmt)):
                    emit(event)
                if app.session_id is not None:
                    break
            if app.session_id is None:
                emit({"type": "diagnostic", "error_code": "wake_missed"})
                return 1
            reference_date = date.today().isoformat()
            question_types = args.question_types or ["open"] * args.turns
            for number, question_type in enumerate(question_types, 1):
                discard_pending(stream)
                key = simulate_gate(app, number, question_type, reference_date, emit)
                while app.active_turn == key:
                    for event in app.push_audio(read_input(stream, fmt), key=key):
                        emit(event)
                        if event.get("event") == "ASR_FINAL" and event["payload"]["status"] == "error":
                            return 1
        except CaptureFailure as exc:
            for event in app.capture_failed(exc.code, exc):
                emit(event)
            return 1
    app.end_session(app.session_id)
    return 0


def capture(fmt: CaptureFormat, device, output: Path, seconds: float) -> dict:
    frames_left = round(seconds * fmt.sample_rate)
    peak = np.zeros(fmt.channels, dtype=np.float64)
    energy = peak.copy()
    clipped = np.zeros(fmt.channels, dtype=np.int64)
    recorded = 0
    created = False
    try:
        with open_input(fmt, device) as stream, output.open("xb") as target:
            created = True
            with wave.open(target, "wb") as writer:
                writer.setparams((fmt.channels, 2, fmt.sample_rate, 0, "NONE", "not compressed"))
                while frames_left:
                    samples = read_input(stream, fmt)[:frames_left]
                    writer.writeframesraw(pcm16(samples))
                    frames_left -= len(samples)
                    recorded += len(samples)
                    peak = np.maximum(peak, np.abs(samples).max(axis=0))
                    energy += np.sum(samples ** 2, axis=0, dtype=np.float64)
                    clipped += ((samples >= 32767 / 32768) | (samples <= -1)).sum(axis=0)
    except BaseException:
        if created:
            output.unlink(missing_ok=True)
        raise
    return {
        "type": "capture", "sample_rate_hz": fmt.sample_rate, "channels": fmt.channels,
        "device": device, "samples_per_channel": recorded, "peak": peak.tolist(),
        "rms_dbfs": (20 * np.log10(np.maximum(np.sqrt(energy / recorded), 1e-12))).tolist(),
        "clipped_samples": clipped.tolist(), "wav": str(output.resolve()),
    }


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.threads < 1 or not -120 <= args.vad_dbfs <= 0 or not args.wake_word.strip():
        parser.error("请核对线程数、VAD 阈值与唤醒词")
    if bool(args.kws) != bool(args.keywords):
        parser.error("独立 KWS 同时需要 --kws 和 --keywords")
    if args.command in ("replay", "evaluate") and not 0 <= args.tail_ms <= 60000:
        parser.error("补帧须在 0 到 60000 ms 之间")
    if args.command == "capture" and (not math.isfinite(args.seconds) or not 0.01 <= args.seconds <= 3600):
        parser.error("录音时长须在 0.01 到 3600 秒之间")
    if args.command == "mic" and (args.turns < 1 or not 0 < args.standby_seconds <= 3600):
        parser.error("轮次数和待机时长须为正，待机至多 3600 秒")
    if args.command in ("mic", "replay"):
        count = args.turns if args.command == "mic" else len(args.wavs)
        if args.question_types and len(args.question_types) != count:
            parser.error("题型数量须和轮次数相同")

    device = int(args.device) if args.device and args.device.isdecimal() else args.device
    try:
        with ExitStack() as stack:
            log = stack.enter_context(args.log.open("x", encoding="utf-8")) if args.log else None

            def emit(event: dict) -> None:
                print(json.dumps(event, ensure_ascii=False, allow_nan=False), flush=True)
                if log is not None:
                    recorded = event
                    if event.get("event") == "TURN_AUDIO_READY":
                        payload = {key: value for key, value in event["payload"].items() if not key.endswith("_ref")}
                        recorded = {**event, "payload": payload}
                    log.write(json.dumps(recorded, ensure_ascii=False, allow_nan=False) + "\n")
                    log.flush()

            if args.command == "devices":
                import sounddevice as sd

                emit({"type": "devices", "devices": list(sd.query_devices())})
                return 0
            if args.command == "capture":
                emit(capture(capture_format(args), device, args.output, args.seconds))
                return 0

            from ..asr import Zipformer, load_hotwords

            front = frontend_config(args)
            denoiser = Gtcrn(args.gtcrn, args.threads) if args.gtcrn and not args.single_channel else None
            recognizer = None
            if args.command != "evaluate" or args.kind != "direction":
                recognizer = Zipformer(args.asr_model, threads=args.threads, variant=args.asr_variant)
            if args.command == "evaluate":
                from .evaluate import evaluate

                emit(evaluate(args, front, denoiser, recognizer))
                return 0

            wav = args.wavs[0] if args.command == "replay" else None
            fmt = capture_format(args, wav)
            scope = stack.enter_context(TemporaryDirectory(prefix="a-stage2-audio-"))
            store = TurnAudioStore(Path(scope), getattr(args, "audio_ttl_seconds", 60.0))
            stack.callback(store.close)
            wake = (KeywordSpotterWake(args.kws, args.keywords, args.wake_word, args.threads)
                    if args.kws else TranscriptionWake(recognizer, args.wake_word, args.vad_dbfs))
            endpoint_cfg = paths.load_config(str(args.endpoint_config)) if args.endpoint_config else None
            app = Stage2A(
                recognizer, wake, fmt, front, denoiser=denoiser, endpoint=args.endpoint,
                endpoint_config=endpoint_cfg, vad_dbfs=args.vad_dbfs,
                hotwords=load_hotwords(args.hotwords) if args.hotwords else None, audio_store=store,
                trace_ticks=args.trace_ticks,
            )
            if args.command == "replay":
                return replay(app, args, emit)
            if args.command == "mic":
                return microphone(app, args, device, emit)
            return serve(app, store, args, device, emit)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"A 模块运行失败：{exc}\n")
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())
