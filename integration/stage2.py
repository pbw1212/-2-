"""Wire A's stage-two audio runtime to C's pre-visit dialogue and E's playback gate."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import ExitStack
import json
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


class Stage2Coordinator:
    """Route A/C/E events serially. C consumes playback before A receives a new gate."""

    def __init__(self, audio: Stage2A, dialogue: DialogService, playback: EModuleService, emit):
        self.audio = audio
        self.dialogue = dialogue
        self.playback = playback
        self.emit = emit
        self.session_id = None

    def start(self):
        """Start a supervised file replay without requiring a separate wake recording."""
        self.session_id = self.audio.begin_session()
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
                pending.extend(self.audio.handle_event(event))
            elif name == "ASR_FINAL":
                pending.extend(self.dialogue.handle(event))
            elif name == "REPLY_REQUEST":
                result, premature_gate = self.playback.handle_reply_request(event)
                if result is None or premature_gate is not None:
                    raise RuntimeError("E did not acknowledge the reply before opening the next turn")
                pending.append(result)
            elif name == "PLAYBACK_RESULT":
                pending.extend(self.dialogue.handle(event))
                if self.is_closed:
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
        from e_module.tts_engine import Tacotron2Engine

        synthesizer = Tacotron2Engine(
            quantize_mode="lstm_converted", vocoder_mode="fast_griffin_lim",
            gl_iters=DEFAULT_FAST_GL_ITERS, max_decoder_steps=1000,
        )
        synthesizer.warmup()
    player = create_default_player(device=args.playback_device, mock=args.player == "mock" or args.tts == "mock")
    if args.require_audio and isinstance(player, MockAudioPlayer):
        raise RuntimeError("no real playback backend is available")
    return EModuleService(
        synthesizer, player, work_dir=args.work_dir / "e",
        mode="tn_psp_ec", clear_speech=True, trim_silence=True,
        on_mic_flush_and_open=flush_capture,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path)
    parser.add_argument("--reference-date")
    parser.add_argument("--work-dir", type=Path, default=Path("integration/runtime/stage2"))
    parser.add_argument("--log", type=Path)
    parser.add_argument("--asr-model", type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--endpoint", default="adaptive_question")
    parser.add_argument("--endpoint-config", type=Path, help="endpoint JSON configuration also used by A")
    parser.add_argument("--vad-dbfs", type=float, default=-45.0)
    parser.add_argument("--wake-word", default="你好助手")
    parser.add_argument("--array", type=Path)
    parser.add_argument("--reference-channel", type=int, default=0)
    parser.add_argument("--model-port", type=int)
    add_faq_options(parser)
    add_intent_options(parser)
    parser.add_argument("--tts", choices=("real", "mock"), default="mock")
    parser.add_argument("--player", choices=("auto", "mock"), default="auto")
    parser.add_argument("--playback-device")
    parser.add_argument("--require-audio", action="store_true")
    commands = parser.add_subparsers(dest="command", required=True)
    replay = commands.add_parser("wav")
    replay.add_argument("wavs", nargs="+", type=Path)
    replay.add_argument("--wake-wav", type=Path)
    replay.add_argument("--tail-ms", type=int, default=2000)
    mic = commands.add_parser("mic")
    mic.add_argument("--device")
    mic.add_argument("--rate", type=int, default=16000)
    mic.add_argument("--channels", type=int, default=1)
    mic.add_argument("--seconds", type=float, default=90.0, help="maximum listening time for this run")
    args = parser.parse_args(argv)
    if args.threads < 1 or (args.command == "wav" and not 0 <= args.tail_ms <= 60000):
        parser.error("invalid thread count or WAV tail padding")
    if args.command == "mic" and not 0 < args.seconds <= 3600:
        parser.error("--seconds must be between 0 and 3600")
    if args.require_audio and (args.tts != "real" or args.player != "auto"):
        parser.error("--require-audio requires --tts real and --player auto")

    try:
        endpoint_config = load_config(str(args.endpoint_config)) if args.endpoint_config else None
    except (OSError, ValueError, AttributeError) as exc:
        parser.error(f"invalid endpoint configuration: {exc}")

    from a_module.module_a.asr import DEFAULT_ASR_MODEL, Zipformer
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
            if args.command == "wav":
                info = sf.info(args.wavs[0])
                fmt = CaptureFormat(info.samplerate, info.channels)
                stream = None
            else:
                fmt = CaptureFormat(args.rate, args.channels)
                device = int(args.device) if args.device and args.device.isdecimal() else args.device
                stream = stack.enter_context(open_input(fmt, device))
            playback = make_playback(args, (lambda _: discard_pending(stream)) if stream is not None else None)
            recognizer = Zipformer(args.asr_model or DEFAULT_ASR_MODEL, threads=args.threads)
            front = FrontendConfig(reference_channel=args.reference_channel, array=ArrayConfig.read(args.array) if args.array else None,
                                   locate=args.array is not None, beamform=args.array is not None)
            audio = Stage2A(recognizer, TranscriptionWake(recognizer, args.wake_word, args.vad_dbfs), fmt, front,
                            endpoint=args.endpoint, endpoint_config=endpoint_config, vad_dbfs=args.vad_dbfs)
            coordinator = Stage2Coordinator(audio, dialogue, playback, emit)
            emit({"type": "run", "input": "wav_replay" if stream is None else "microphone", "asr": "zipformer",
                  "tts": args.tts, "playback": type(playback.player).__name__, "endpoint": args.endpoint,
                  "endpoint_config": str(args.endpoint_config) if args.endpoint_config else None,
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
                  "summary": summary})
            if args.command == "mic" and not coordinator.is_closed:
                return 1
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        parser.exit(1, f"Stage-two integration failed: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
