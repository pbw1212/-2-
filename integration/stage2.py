"""Wire A's stage-two audio runtime to C's pre-visit dialogue and E's playback gate."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
import json
import os
from pathlib import Path
import sys
from time import monotonic

import numpy as np
import soundfile as sf

from a_module.module_a.stage2.capture import CaptureFailure, CaptureFormat, discard_pending, open_input, read_input, wav_blocks
from a_module.module_a.stage2.frontend import ArrayConfig, FrontendConfig
from a_module.module_a.stage2.runtime import Stage2A
from a_module.module_a.stage2.wake import TranscriptionWake
from b_module.paths import load_config
from c_module.dialog import DialogService
from c_module.faq import add_faq_options
from c_module.field_model import LocalFieldModel, add_intent_options, intent_model_options
from e_module.audio_player import MockAudioPlayer, create_default_player
from e_module.config import DEFAULT_FAST_GL_ITERS
from e_module.e_service import EModuleService
from e_module.handoff_store import HANDOFF_FIELD_KEYS, HandoffStore
from e_module.tts_backends import create_tts_engine


class _AliasTranscriptionWake(TranscriptionWake):
    """Accept common polite homophone '您好助手' when default wake word '你好助手' is configured."""

    def _match(self, text: str) -> str | None:
        compact = "".join(text.split())
        aliases = ("你好助手", "您好助手") if self._word == "你好助手" else (self._word,)
        for alias in aliases:
            if alias in compact:
                return alias
        return None


def _sync_c_summary_to_handoff(
    handoff_store: HandoffStore,
    c_summary: dict,
    *,
    authorize: bool = False,
    confirmed_reply_id: str | None = None,
    confirmed_turn_id: int | None = None,
    spoken_confirm_text: str | None = None,
) -> dict:
    """Persist C's confirmed pre-visit summary into E's read-only HandoffStore."""
    fields_in = c_summary.get("fields") or {}
    handoff_fields: dict[str, dict[str, str]] = {}
    unconfirmed = list(c_summary.get("unconfirmed_fields") or [])
    for key in HANDOFF_FIELD_KEYS:
        entry = fields_in.get(key)
        if not isinstance(entry, dict):
            continue
        status = entry.get("status")
        if status in ("unknown", "skipped"):
            if key not in unconfirmed:
                unconfirmed.append(key)
            continue
        val = entry.get("value")
        raw = entry.get("raw")
        if status == "denied":
            display = (raw if isinstance(raw, str) and raw.strip() else val) or "否认"
        elif key == "current_medication" and isinstance(raw, str) and raw.strip():
            display = raw.strip()
        else:
            display = val if isinstance(val, str) and val.strip() else (raw or "")
        display = str(display).strip()
        if not display:
            continue
        src = entry.get("source")
        if src not in ("self_report", "confirmed_history"):
            src = "self_report"
        handoff_fields[key] = {"value": display, "source": src}

    saved = handoff_store.save_summary(
        summary_id=str(c_summary["summary_id"]),
        session_id=str(c_summary["session_id"]),
        revision=int(c_summary["revision"]),
        fields=handoff_fields,
        unconfirmed_fields=unconfirmed,
        shared=False,
        confirmed_reply_id=confirmed_reply_id,
        confirmed_turn_id=confirmed_turn_id,
        spoken_confirm_text=spoken_confirm_text,
    )
    if authorize:
        handoff_store.authorize_handoff(saved["summary_id"], saved["revision"])
    return handoff_store.read_handoff(saved["summary_id"])


class Stage2Coordinator:
    """Route A/C/E events serially. C consumes playback before A receives a new gate."""

    def __init__(
        self,
        audio: Stage2A,
        dialogue: DialogService,
        playback: EModuleService,
        emit,
        *,
        handoff_store: HandoffStore | None = None,
        auto_share_handoff: bool = False,
        on_wake_announce=None,
        status_out=None,
    ):
        self.audio = audio
        self.dialogue = dialogue
        self.playback = playback
        self.emit = emit
        self.handoff_store = handoff_store
        self.auto_share_handoff = auto_share_handoff
        self.on_wake_announce = on_wake_announce
        self.status_out = status_out
        self.session_id = None
        self._saved_reply_meta: tuple[str, int, str] | None = None
        self.handoff_result: dict | None = None

    def _status(self, message: str) -> None:
        if self.status_out is not None:
            print(message, file=self.status_out, flush=True)

    def _sync_handoff_if_saved(self) -> None:
        if self.handoff_store is None or self.session_id is None or self.handoff_result is not None:
            return
        c_summary = self.dialogue.store.get(self.session_id)
        if not c_summary:
            return
        reply_id, turn_id, spoken = self._saved_reply_meta or (None, None, None)
        self.handoff_result = _sync_c_summary_to_handoff(
            self.handoff_store,
            c_summary,
            authorize=self.auto_share_handoff,
            confirmed_reply_id=reply_id,
            confirmed_turn_id=turn_id,
            spoken_confirm_text=spoken,
        )
        self.emit({"type": "handoff", **self.handoff_result})
        self._status(
            f"[交接] summary_id={self.handoff_result.get('summary_id')} "
            f"status={self.handoff_result.get('status')}"
        )

    def start(self):
        """Start a supervised file replay without requiring a separate wake recording."""
        self.session_id = self.audio.begin_session()
        self._saved_reply_meta = None
        self.handoff_result = None
        self.route(self.dialogue.start_session(self.session_id))

    @property
    def is_closed(self):
        return self.session_id is not None and self.dialogue.is_closed(self.session_id)

    def route(self, events):
        pending = deque(events)
        while pending:
            event = pending.popleft()
            self.emit(event)
            if event.get("type") == "wake":
                self.session_id = event["session_id"]
                self._saved_reply_meta = None
                self.handoff_result = None
                wake_word = event.get("keyword") or event.get("word", "")
                self._status(f"[唤醒] 已识别唤醒词「{wake_word}」，准备开始预问诊…")
                if self.on_wake_announce is not None:
                    self.on_wake_announce(self.session_id)
                pending.extend(self.dialogue.start_session(self.session_id))
                continue
            name = event.get("event")
            if name == "TURN_CONTEXT":
                self.audio.handle_event(event)
                listen = self.playback.handle_turn_context(event)
                if listen is None:
                    raise RuntimeError("E did not release the expected turn")
                pending.append(listen)
            elif name == "LISTEN_START":
                self._status(f"[请说话] 第 {event.get('turn_id')} 轮已开启麦克风（说完请停顿约1秒）…")
                pending.extend(self.audio.handle_event(event))
            elif name == "ASR_FINAL":
                payload = event.get("payload") or {}
                text = (payload.get("final_text") or "").strip()
                if payload.get("status") == "ok" and text:
                    self._status(f"[您说] {text}")
                elif payload.get("status") == "no_input":
                    self._status("[提示] 刚刚未检测到有效语音，请再说一次…")
                pending.extend(self.dialogue.handle(event))
            elif name == "REPLY_REQUEST":
                payload = event.get("payload") or {}
                reply_text = (payload.get("reply_text") or "").strip()
                if payload.get("action") == "saved":
                    self._saved_reply_meta = (
                        str(payload.get("reply_id", "")),
                        int(event.get("turn_id", 0)),
                        reply_text,
                    )
                self._status(f"[助手] {reply_text}")
                result, premature_gate = self.playback.handle_reply_request(event)
                if result is None or premature_gate is not None:
                    raise RuntimeError("E did not acknowledge the reply before opening the next turn")
                pending.append(result)
            elif name == "PLAYBACK_RESULT":
                pending.extend(self.dialogue.handle(event))
                if self.is_closed:
                    self._sync_handoff_if_saved()
                    self.audio.end_session(self.session_id)

    def replay_turn(self, wav, tail_ms):
        key = self.audio.active_turn
        if key is None:
            raise RuntimeError("A has no active turn for this WAV")
        fmt = self.audio.capture_format
        for samples in wav_blocks(wav, fmt):
            self.route(self.audio.push_audio(samples, key=key))
            if self.audio.active_turn != key:
                return
        remaining = fmt.sample_rate * tail_ms // 1000
        while self.audio.active_turn == key and remaining > 0:
            size = min(remaining, fmt.block_samples)
            remaining -= size
            self.route(self.audio.push_audio(np.zeros((size, fmt.channels), np.float32), key=key))
        self.route(self.audio.finish_input(key=key))

    def replay_wake(self, wav):
        for samples in wav_blocks(wav, self.audio.capture_format):
            self.route(self.audio.push_audio(samples))
            if self.session_id is not None:
                return
        self.route(self.audio.finish_input())
        if self.session_id is None:
            raise RuntimeError("wake phrase was not detected in the WAV")


def make_playback(args, flush_capture):
    if args.tts == "mock":
        from .coordinator import _LightweightMockSynthesizer

        synthesizer = _LightweightMockSynthesizer()
    else:
        synthesizer = create_tts_engine(backend=args.tts, num_threads=args.threads)
        synthesizer.warmup()
    player = create_default_player(device=args.playback_device, mock=args.player == "mock" or args.tts == "mock")
    if args.require_audio and isinstance(player, MockAudioPlayer):
        raise RuntimeError("no real playback backend is available")
    return EModuleService(
        synthesizer, player, work_dir=args.work_dir / "e",
        mode="tn_psp_ec", clear_speech=True, trim_silence=True,
        enable_pipelined=not args.no_pipelined,
        speaking_style=args.speaking_style,
        on_mic_flush_and_open=flush_capture,
    )


def _prepare_wake_announcer(playback: EModuleService, prompt: str, work_dir: Path, status_out):
    text = prompt.strip()
    if not text:
        return None
    wake_wav = work_dir / "e" / "wake_ack.wav"
    try:
        synth_kwargs = EModuleService._filter_supported_kwargs(
            playback.synthesizer.synthesize,
            {
                "text": text,
                "output_wav": wake_wav,
                "mode": playback.mode,
                "action": "wake_ack",
                "pause_ms": playback.pause_ms,
                "cacheable": True,
                "use_cache": True,
                "clear_speech": playback.clear_speech,
                "trim_silence": playback.trim_silence,
                "speaking_style": playback.speaking_style,
            },
        )
        playback.synthesizer.synthesize(**synth_kwargs)
    except Exception as exc:
        if status_out is not None:
            print(f"[警告] 唤醒提示音预合成失败: {exc}", file=status_out, flush=True)
        return None

    def _announce(_session_id: str) -> None:
        if status_out is not None:
            print(f"[助手] {text}", file=status_out, flush=True)
        outcome = playback.player.play(wake_wav)
        if outcome.success:
            playback.player.stop()

    return _announce


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--reference-date")
    parser.add_argument("--work-dir", type=Path, default=Path("integration/runtime/stage2"))
    parser.add_argument("--log", type=Path)
    parser.add_argument("--asr-model", type=Path)
    parser.add_argument(
        "--asr-variant", choices=("x-asr", "compact"), default="x-asr",
        help="use compact with weights installed by a_module/fetch_models.py --stage2-compact",
    )
    parser.add_argument(
        "--pi-low-latency", action="store_true",
        help="warm up ASR before opening the microphone and request low-latency capture",
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--asr-threads", type=int, help="ASR thread count, independent of TTS")
    parser.add_argument("--endpoint", default="adaptive_question")
    parser.add_argument("--endpoint-config", type=Path, help="endpoint JSON configuration also used by A")
    parser.add_argument("--vad-dbfs", type=float, default=-45.0)
    parser.add_argument("--wake-word", default="你好助手")
    parser.add_argument("--array", type=Path)
    parser.add_argument("--reference-channel", type=int, default=0)
    parser.add_argument("--model-port", type=int)
    add_faq_options(parser)
    add_intent_options(parser)
    parser.add_argument(
        "--tts",
        choices=("real", "tacotron2", "matcha_vocos", "vits_aishell3", "mock"),
        default="mock",
    )
    parser.add_argument("--player", choices=("auto", "mock"), default="auto")
    parser.add_argument("--playback-device")
    parser.add_argument("--require-audio", action="store_true")
    parser.add_argument("--no-pipelined", action="store_true", help="disable sentence-level pipelined TTS synthesis")
    parser.add_argument("--speaking-style", default="field_protected")
    parser.add_argument("--handoff-db", type=Path, help="optional SQLite path for doctor-view HandoffStore sync")
    parser.add_argument("--share-handoff", action="store_true", help="authorize saved summary for doctor view")
    parser.add_argument("--wake-prompt", default="我在，请说。", help="spoken ack after wake (empty disables)")
    parser.add_argument("--no-status-hints", action="store_true", help="suppress Chinese progress hints on stderr")
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("wav")
    replay.add_argument("wavs", nargs="+", type=Path)
    replay.add_argument("--wake-wav", type=Path)
    replay.add_argument("--tail-ms", type=int, default=2000)
    mic = commands.add_parser("mic")
    mic.add_argument("--device")
    mic.add_argument("--capture-latency", choices=("low", "high"), help="override the PortAudio latency setting")
    mic.add_argument("--rate", type=int, default=16000)
    mic.add_argument("--channels", type=int, default=1)
    mic.add_argument("--seconds", type=float, default=90.0, help="maximum listening time for this run")
    args = parser.parse_args(argv)
    asr_threads = args.threads if args.asr_threads is None else args.asr_threads
    if min(args.threads, asr_threads) < 1 or (args.command == "wav" and not 0 <= args.tail_ms <= 60000):
        parser.error("invalid thread count or WAV tail padding")
    if args.command == "mic" and not 0 < args.seconds <= 3600:
        parser.error("--seconds must be between 0 and 3600")
    if args.require_audio and (args.tts == "mock" or args.player != "auto"):
        parser.error("--require-audio requires a real TTS backend and --player auto")

    try:
        endpoint_config = load_config(str(args.endpoint_config)) if args.endpoint_config else None
    except (OSError, ValueError, AttributeError) as exc:
        parser.error(f"invalid endpoint configuration: {exc}")

    from a_module.module_a.asr import FINAL_PADDING_MS, Zipformer
    try:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        with ExitStack() as stack:
            log = stack.enter_context(args.log.open("x", encoding="utf-8")) if args.log else None

            def emit(event):
                line = json.dumps(event, ensure_ascii=False, allow_nan=False)
                print(line, flush=True)
                if log is not None:
                    log.write(line + "\n")
                    log.flush()

            model = LocalFieldModel(args.model_port) if args.model_port is not None else None
            dialogue = stack.enter_context(DialogService(
                args.db or args.work_dir / "stage2.sqlite", reference_date=args.reference_date,
                fallback_extractor=model.fallback if model else None,
                retriever=args.retriever, segmenter=args.segmenter,
                pkuseg_model=args.pkuseg_model, pinyin_assist=args.pinyin_assist,
                **intent_model_options(args, emit),
            ))
            stream_ref = [None]
            if args.command == "wav":
                info = sf.info(args.wavs[0])
                fmt = CaptureFormat(info.samplerate, info.channels)
                device = None
            else:
                fmt = CaptureFormat(args.rate, args.channels)
                device = int(args.device) if args.device and args.device.isdecimal() else args.device
            status_out = None if args.no_status_hints else sys.stderr
            if stream_ref is not None and args.command == "mic" and status_out is not None:
                print("[加载] 正在初始化本地语音识别与离线语音合成模型…", file=status_out, flush=True)
            handoff_store = HandoffStore(args.handoff_db) if args.handoff_db else None
            if handoff_store is not None:
                stack.callback(handoff_store.close)
            playback = make_playback(
                args,
                (lambda _: discard_pending(stream_ref[0]) if stream_ref[0] is not None else None) if args.command != "wav" else None,
            )
            wake_announcer = _prepare_wake_announcer(playback, args.wake_prompt, args.work_dir, status_out)
            recognizer = Zipformer(
                args.asr_model, threads=asr_threads, variant=args.asr_variant,
            )
            if args.pi_low_latency:
                recognizer.warmup()
            front = FrontendConfig(reference_channel=args.reference_channel, array=ArrayConfig.read(args.array) if args.array else None,
                                   locate=args.array is not None, beamform=args.array is not None)
            audio = Stage2A(recognizer, _AliasTranscriptionWake(recognizer, args.wake_word, args.vad_dbfs), fmt, front,
                            endpoint=args.endpoint, endpoint_config=endpoint_config, vad_dbfs=args.vad_dbfs)
            coordinator = Stage2Coordinator(
                audio, dialogue, playback, emit,
                handoff_store=handoff_store,
                auto_share_handoff=args.share_handoff,
                on_wake_announce=wake_announcer,
                status_out=status_out,
            )
            stream = None
            capture_latency = None
            if args.command != "wav":
                capture_latency = args.capture_latency or ("low" if args.pi_low_latency else None)
                stream = stack.enter_context(open_input(fmt, device, latency=capture_latency))
                stream_ref[0] = stream
            emit({"type": "run", "input": "wav_replay" if stream is None else "microphone", "asr": "zipformer",
                  "tts": args.tts, "playback": type(playback.player).__name__, "endpoint": args.endpoint,
                  "endpoint_config": str(args.endpoint_config) if args.endpoint_config else None,
                  "pipelined": not args.no_pipelined, "speaking_style": args.speaking_style,
                  "pi_low_latency": args.pi_low_latency, "asr_threads": asr_threads,
                  "asr_variant": args.asr_variant, "asr_model_id": recognizer.model_id,
                  "asr_final_padding_ms": FINAL_PADDING_MS,
                  "capture_latency_requested": capture_latency,
                  "capture_latency_ms": round(stream.latency * 1000, 2) if stream is not None else None,
                  "rate": fmt.sample_rate, "channels": fmt.channels})

            if stream is None:
                if args.wake_wav:
                    coordinator.replay_wake(args.wake_wav)
                else:
                    coordinator.start()
                for wav in args.wavs:
                    if coordinator.is_closed:
                        raise RuntimeError("dialogue closed before all input files were consumed")
                    emit({"type": "wav_input", "name": wav.name})
                    coordinator.replay_turn(wav, args.tail_ms)
            else:
                discard_pending(stream)
                if status_out is not None:
                    print(f"[就绪] 请对麦克风说「{args.wake_word}」开始（最久等待 {int(args.seconds)} 秒）…", file=status_out, flush=True)
                deadline = monotonic() + args.seconds
                while not coordinator.is_closed and monotonic() < deadline:
                    try:
                        samples = read_input(stream, fmt)
                    except CaptureFailure as error:
                        had_active_turn = audio.active_turn is not None
                        coordinator.route(audio.capture_failed(error.code, error))
                        if not had_active_turn or error.code != "input_overflow":
                            raise
                    else:
                        coordinator.route(audio.push_audio(samples, key=audio.active_turn))

            summary = dialogue.store.get(coordinator.session_id) if coordinator.session_id else None
            emit({"type": "result", "session_id": coordinator.session_id, "closed": coordinator.is_closed,
                  "summary": summary, "handoff": coordinator.handoff_result})
            if args.command == "mic" and not coordinator.is_closed:
                return 1
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Stage-two integration failed: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
