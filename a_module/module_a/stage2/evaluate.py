"""Replay independently labeled batches for the four A-stage2 comparisons."""

from __future__ import annotations

from dataclasses import asdict, replace
from datetime import date
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import soundfile as sf

from b_module import paths, protocol

from ..pcm import SAMPLE_RATE
from ..text_metrics import edit_distance, normalize
from .capture import CaptureFormat, wav_blocks
from .frontend import Frontend, FrontendConfig
from .runtime import Stage2A
from .wake import KeywordSpotterWake, TranscriptionWake


def pctl(values: list[float], quantile: int) -> float | None:
    return round(float(np.percentile(values, quantile)), 2) if values else None


def angular_error(first: float, second: float) -> float:
    return abs((first - second + 180) % 360 - 180)


def input_info(args, wav: Path) -> tuple[CaptureFormat, float]:
    info = sf.info(wav)
    fmt = CaptureFormat(
        info.samplerate if args.rate is None else args.rate,
        info.channels if args.channels is None else args.channels,
    )
    if not info.frames or (fmt.sample_rate, fmt.channels) != (info.samplerate, info.channels):
        raise ValueError(f"录音为空或格式与配置不一致 {wav}")
    return fmt, info.duration * 1000


def direction(wav: Path, fmt: CaptureFormat, config: FrontendConfig, expected: float) -> dict:
    front = Frontend(fmt, replace(config, locate=True, beamform=False, fixed_angle=None))
    estimates: list[int] = []
    for samples in wav_blocks(wav, fmt):
        front.push(samples)
        if front.new_angle is not None:
            estimates.append(front.new_angle)
    errors = [angular_error(angle, expected) for angle in estimates]
    return {
        "expected_deg": expected,
        "estimates_deg": estimates,
        "absolute_errors_deg": errors,
        "median_error_deg": pctl(errors, 50),
        "jumps_over_45_deg": sum(angular_error(a, b) > 45 for a, b in zip(estimates, estimates[1:])),
    }


def transcribe(wav: Path, fmt: CaptureFormat, config: FrontendConfig, denoiser, recognizer) -> tuple[str, float]:
    front = Frontend(fmt, config, denoiser)
    decoder = recognizer.stream()
    processing_ms = 0.0
    for samples in wav_blocks(wav, fmt):
        start = perf_counter()
        frames = front.push(samples)
        processing_ms += (perf_counter() - start) * 1000
        for frame in frames:
            decoder.push(frame.recognition)
    start = perf_counter()
    last = front.finish()
    processing_ms += (perf_counter() - start) * 1000
    for frame in last:
        decoder.push(frame.recognition)
    return decoder.finish(), round(processing_ms, 2)


def detect_wake(wav: Path, fmt: CaptureFormat, config: FrontendConfig, wake) -> list[dict]:
    front = Frontend(fmt, FrontendConfig(reference_channel=config.reference_channel))
    wake.reset()
    sample_count = 0
    hits: list[dict] = []

    def observe(frames, phase: str) -> None:
        nonlocal sample_count
        for frame in frames:
            sample_count += len(frame.reference) // 2
            if word := wake.push(frame.reference):
                hits.append({"keyword": word, "input_audio_ms": sample_count * 1000 / SAMPLE_RATE,
                             "phase": phase})
                wake.reset()

    for samples in wav_blocks(wav, fmt):
        observe(front.push(samples), "stream")
    observe(front.finish(), "flush")
    if word := wake.finish():
        hits.append({"keyword": word, "input_audio_ms": sample_count * 1000 / SAMPLE_RATE, "phase": "flush"})
    return hits


def endpoint_run(
    wav: Path, fmt: CaptureFormat, config: FrontendConfig, denoiser, recognizer,
    args, question_type: str, strategy: str, endpoint_config,
) -> tuple[dict | None, dict]:
    app = Stage2A(
        recognizer, TranscriptionWake(recognizer, args.wake_word, args.vad_dbfs),
        fmt, config, denoiser=denoiser, endpoint=strategy, endpoint_config=endpoint_config,
        vad_dbfs=args.vad_dbfs,
    )
    key = app.begin_session(), 1
    app.handle_event(protocol.make_event("TURN_CONTEXT", *key, {
        "question_type": question_type,
        "expected_slots": [],
        "expected_slot": None,
        "dialog_phase": "confirming" if question_type == "yes_no" else "collecting",
        "reference_date": date.today().isoformat(),
    }))
    events = app.handle_event(protocol.make_event("LISTEN_START", *key, {"mic_buffer_flushed": True}))
    for samples in wav_blocks(wav, fmt):
        if app.active_turn is None:
            break
        events.extend(app.push_audio(samples, key=key))

    padding = args.tail_ms * fmt.sample_rate // 1000
    while app.active_turn == key and padding:
        size = min(padding, fmt.block_samples)
        padding -= size
        events.extend(app.push_audio(np.zeros((size, fmt.channels), dtype=np.float32), key=key))
    events.extend(app.finish_input(key=key))
    stop = next((item for item in events if item.get("event") == "TURN_STOP"), None)
    final = next(item for item in events if item.get("event") == "ASR_FINAL")
    return stop, final


def labeled_time(case: dict, field: str, duration: float) -> float:
    value = case.get(field)
    if type(value) not in (int, float) or not 0 <= value <= duration:
        raise ValueError(f"{case['id']} 的 {field} 须是录音范围内的毫秒数")
    return float(value)


def summary(kind: str, rows: list[dict]) -> dict:
    if kind == "direction":
        errors = [value for row in rows for value in row["absolute_errors_deg"]]
        return {
            "estimates": len(errors), "median_error_deg": pctl(errors, 50),
            "p90_error_deg": pctl(errors, 90),
            "jumps_over_45_deg": sum(row["jumps_over_45_deg"] for row in rows),
        }
    if kind == "frontend":
        edits = sum(row["character_errors"] for row in rows)
        characters = sum(row["reference_characters"] for row in rows)
        return {
            "character_errors": edits, "reference_characters": characters,
            "cer": edits / characters,
            "key_phrases_hit": sum(row["key_phrases_hit"] for row in rows),
            "key_phrases_total": sum(row["key_phrases_total"] for row in rows),
            "frontend_median_ms": pctl([row["frontend_ms"] for row in rows], 50),
        }
    if kind == "wake":
        positive = [row for row in rows if row["wake_present"]]
        negative = [row for row in rows if not row["wake_present"]]
        delays = [row["trigger_delay_ms"] for row in positive if row["trigger_delay_ms"] is not None]
        return {
            "hits": sum(bool(row["triggers"]) for row in positive),
            "misses": sum(not row["triggers"] for row in positive),
            "positives": len(positive),
            "false_triggers": sum(len(row["triggers"]) for row in negative),
            "negative_seconds": round(sum(row["source_audio_ms"] for row in negative) / 1000, 3),
            "streaming_delay_median_ms": pctl(delays, 50),
            "streaming_delay_n": len(delays),
        }

    speech = [row for row in rows if row["truth_end_ms"] is not None]
    normal = [row for row in speech if row["stop_reason"] in ("fixed_silence", "adaptive_silence")]
    early = sum(row["early"] for row in normal)
    latency = [row["latency_ms"] for row in normal if row["latency_ms"] is not None]
    finalize = [row["stop_to_final_ms"] for row in normal if row["stop_to_final_ms"] is not None]
    return {
        "speech_turns": len(speech), "early": early, "early_denominator": len(normal),
        "early_rate": early / len(normal) if normal else None,
        "untriggered": sum(row["stop_reason"] is None for row in speech),
        "abnormal_stops": sum(row["stop_reason"] in ("timeout", "no_speech") for row in speech),
        "endpoint_median_ms": pctl(latency, 50), "endpoint_p90_ms": pctl(latency, 90),
        "endpoint_latency_n": len(latency),
        "stop_to_final_median_ms": pctl(finalize, 50), "stop_to_final_p90_ms": pctl(finalize, 90),
        "silence_cases": len(rows) - len(speech),
        "silence_no_input": sum(row["status"] == "no_input" and row["truth_end_ms"] is None for row in rows),
    }


def evaluate(args, config: FrontendConfig, denoiser, recognizer) -> dict:
    data = json.loads(args.manifest.read_text(encoding="utf-8-sig"))
    cases = data.get("cases") if isinstance(data, dict) else None
    if not isinstance(cases, list) or not cases:
        raise ValueError("评测清单须包含非空 cases 数组")
    ids: set[str] = set()
    results: dict[str, list[dict]] = {}
    single = FrontendConfig(reference_channel=config.reference_channel)
    compares = [("single", single, None)]
    if config.array is not None:
        beam = replace(config, locate=config.fixed_angle is None, beamform=True)
        compares.append(("delay_sum", beam, None))
        if denoiser is not None:
            compares.append(("delay_sum_gtcrn", beam, denoiser))
    elif denoiser is not None:
        compares.append(("single_gtcrn", single, denoiser))

    detectors = {}
    if args.kind == "wake":
        detectors["transcription"] = TranscriptionWake(recognizer, args.wake_word, args.vad_dbfs)
        if args.kws:
            detectors["kws"] = KeywordSpotterWake(args.kws, args.keywords, args.wake_word, args.threads)
    endpoint_config = paths.load_config(str(args.endpoint_config) if args.endpoint_config else None)
    tolerance = float(endpoint_config["evaluation"]["tolerance_ms"])

    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get("id"), str) or not case["id"] or case["id"] in ids:
            raise ValueError("评测样本需有唯一的非空 id")
        if not isinstance(case.get("wav"), str) or not case["wav"]:
            raise ValueError(f"{case['id']} 缺少 wav")
        ids.add(case["id"])
        wav = (args.manifest.parent / case["wav"]).resolve()
        fmt, duration = input_info(args, wav)
        row = {
            "case_id": case["id"], "wav": case["wav"], "speaker": case.get("speaker"),
            "source_audio_ms": round(duration, 2), "capture": asdict(fmt),
        }
        if args.kind == "direction":
            angle = case.get("angle_deg")
            if type(angle) not in (int, float) or not math.isfinite(angle):
                raise ValueError(f"{case['id']} 缺少有效 angle_deg")
            results.setdefault("gcc_phat", []).append({**row, **direction(wav, fmt, config, angle)})
        elif args.kind == "frontend":
            reference = case.get("reference_text")
            if not isinstance(reference, str) or not normalize(reference):
                raise ValueError(f"{case['id']} 缺少有效 reference_text")
            phrases = case.get("key_phrases", [])
            if not isinstance(phrases, list) or any(not isinstance(p, str) or not normalize(p) for p in phrases):
                raise ValueError(f"{case['id']} 的 key_phrases 须为非空短语数组")
            for name, front, nr in compares:
                text, processing_ms = transcribe(wav, fmt, front, nr, recognizer)
                norm = normalize(text)
                results.setdefault(name, []).append({
                    **row, "text": text, "reference_text": reference,
                    "character_errors": edit_distance(normalize(reference), norm),
                    "reference_characters": len(normalize(reference)),
                    "key_phrases_hit": sum(normalize(p) in norm for p in phrases),
                    "key_phrases_total": len(phrases), "frontend_ms": processing_ms,
                })
        elif args.kind == "wake":
            present = case.get("wake_present")
            if type(present) is not bool:
                raise ValueError(f"{case['id']} 的 wake_present 须为布尔值")
            end = labeled_time(case, "wake_end_ms", duration) if present and "wake_end_ms" in case else None
            for name, wake in detectors.items():
                hits = detect_wake(wav, fmt, config, wake)
                delay = hits[0]["input_audio_ms"] - end if end is not None and hits and hits[0]["phase"] == "stream" else None
                results.setdefault(name, []).append({
                    **row, "wake_present": present, "triggers": hits, "trigger_delay_ms": delay,
                })
        else:
            if "speech_end_ms" not in case:
                raise ValueError(f"{case['id']} 缺少 speech_end_ms，静音用 null")
            end = None if case["speech_end_ms"] is None else labeled_time(case, "speech_end_ms", duration)
            question = case.get("question_type", "open")
            if question not in ("open", "targeted", "yes_no", "unknown"):
                raise ValueError(f"{case['id']} 的 question_type 不合法")
            for name in ("fixed", "adaptive_question", "adaptive_text"):
                stop, final = endpoint_run(wav, fmt, config, denoiser, recognizer, args, question, name, endpoint_config)
                stop_ms = stop["payload"]["decision_audio_ms"] if stop else None
                reason = stop["payload"]["reason"] if stop else None
                normal = reason in ("fixed_silence", "adaptive_silence")
                delta = stop_ms - end if end is not None and normal else None
                early = delta is not None and delta < -tolerance
                results.setdefault(name, []).append({
                    **row, "question_type": question, "truth_end_ms": end, "decision_ms": stop_ms,
                    "stop_reason": reason, "early": early, "latency_ms": None if early else delta,
                    "stop_to_final_ms": final["emitted_mono_ms"] - stop["emitted_mono_ms"] if stop else None,
                    "status": final["payload"]["status"], "text": final["payload"]["final_text"],
                    "end_audio_ms": final["payload"]["end_audio_ms"],
                })

    return {
        "type": "evaluation", "kind": args.kind, "dataset": data.get("dataset", args.manifest.stem),
        "source": data.get("source", "unspecified"), "case_count": len(cases), "platform": platform.platform(),
        "execution": "local_wav_replay", "tail_padding_ms": args.tail_ms if args.kind == "endpoint" else 0,
        "frontend_config": asdict(config),
        "asr_model": str(args.asr_model) if args.asr_model else "default_zipformer_int8",
        "gtcrn_model": args.gtcrn.name if denoiser is not None else None,
        "endpoint_config": str(args.endpoint_config) if args.endpoint_config else "default_b_endpoint",
        "endpoint_tolerance_ms": tolerance,
        "vad_dbfs": args.vad_dbfs,
        "methods": {
            name: {"summary": summary(args.kind, rows), "cases": rows}
            for name, rows in results.items()
        },
    }
