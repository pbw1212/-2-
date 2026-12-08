"""Paired replay of the standard and Raspberry Pi ASR settings."""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
from io import BytesIO
import json
from pathlib import Path
import platform
from time import perf_counter

import numpy as np
import soundfile as sf

from a_module.module_a.asr import DEFAULT_ASR_MODEL, FINAL_PADDING_MS, Zipformer
from a_module.module_a.stage2.capture import CaptureFormat
from a_module.module_a.stage2.frontend import Frontend, FrontendConfig
from a_module.module_a.stage2.runtime import Stage2A
from a_module.module_a.stage2.wake import TranscriptionWake
from a_module.module_a.text_metrics import edit_distance, normalize
from b_module import annotate, dataset, paths, protocol

A_ROOT = DEFAULT_ASR_MODEL.parents[1]
SENIOR_REV = "d1ddfa691c4b9f434a5e6abb5103e68e1c7280cb"
SENIOR_PILOT = A_ROOT / "第二阶段汇报材料" / "SeniorTalk评测明细.json"
PRESETS = {"baseline": "x-asr", "compact": "compact"}


def read_senior_clips(shard_dir: Path):
    import pyarrow.parquet as pq

    pilot = json.loads(SENIOR_PILOT.read_text(encoding="utf-8-sig"))
    selected = {row["test_row"]: row["utterance_id"] for row in pilot["per_utterance"]}
    index = 0
    for path in sorted(shard_dir.glob("test-?????-of-00003.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=128, columns=["path", "text"]):
            for row in batch.to_pylist():
                if index in selected:
                    audio = row["path"]
                    if audio["path"].replace("\\", "/").split("/")[-1] != selected[index]:
                        raise ValueError(f"SeniorTalk 分片版本或排序不符，行号 {index}")
                    samples, rate = sf.read(BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
                    yield str(index), row["text"], samples, CaptureFormat(rate, samples.shape[1])
                    del selected[index]
                index += 1
    if selected or index != pilot["official_test_utterances"]:
        raise ValueError("SeniorTalk 测试分片不完整")


def quality(reference: str, prediction: str) -> dict:
    reference, prediction = normalize(reference), normalize(prediction)
    return {
        "chars": len(reference),
        "edits": edit_distance(reference, prediction),
        "empty": not prediction,
    }


def decode_sentence(model, samples, fmt):
    start = perf_counter()
    frontend = Frontend(fmt, FrontendConfig())
    decoder = model.stream()
    for offset in range(0, len(samples), fmt.block_samples):
        for frame in frontend.push(samples[offset:offset + fmt.block_samples]):
            decoder.push(frame.recognition)
    for frame in frontend.finish():
        decoder.push(frame.recognition)
    closing = perf_counter()
    prediction = decoder.finish()
    end = perf_counter()
    return prediction, {
        "compute_ms": round((end - start) * 1000, 3),
        "finish_ms": round((end - closing) * 1000, 3),
        "audio_ms": len(samples) * 1000 / fmt.sample_rate,
    }


def replay_turn(model, case_audio, question_type):
    fmt = CaptureFormat(case_audio.sample_rate)
    app = Stage2A(model, TranscriptionWake(model, "你好助手", -45.0), fmt)
    key = app.begin_session(), 1
    app.handle_event(protocol.make_event("TURN_CONTEXT", *key, {
        "question_type": question_type,
        "dialog_phase": "confirming" if question_type == "yes_no" else "collecting",
        "reference_date": date.today().isoformat(),
        "expected_slots": [],
    }))
    app.handle_event(protocol.make_event("LISTEN_START", *key, {"mic_buffer_flushed": True}))
    samples = case_audio.samples.astype(np.float32)[:, None]
    events = []
    start = perf_counter()
    for offset in range(0, len(samples), fmt.block_samples):
        events.extend(app.push_audio(samples[offset:offset + fmt.block_samples], key=key))
        if app.active_turn is None:
            break
    events.extend(app.finish_input(key=key))
    compute_ms = (perf_counter() - start) * 1000
    stop = next((event for event in events if event.get("event") == "TURN_STOP"), None)
    final = next(event for event in events if event.get("event") == "ASR_FINAL")
    return {
        "text": final["payload"]["final_text"],
        "status": final["payload"]["status"],
        "endpoint_audio_ms": stop["payload"]["decision_audio_ms"] if stop else None,
        "stop_to_final_ms": final["emitted_mono_ms"] - stop["emitted_mono_ms"] if stop else None,
        "compute_ms": round(compute_ms, 3),
        "audio_ms": final["payload"]["end_audio_ms"],
    }


def compare_turns(model):
    config = paths.load_config()
    labels = json.loads((A_ROOT / "examples" / "clinic" / "cases.json").read_text(encoding="utf-8"))
    references = {row["id"]: "".join(row["parts"]) for row in labels}
    for spec in dataset.load_cases():
        audio = dataset.build_case_audio(spec, config=config, use_cache=False)
        annotation = annotate.annotate_case(spec, audio, config)
        row = replay_turn(model, audio, spec.question_type)
        text = row.pop("text") or ""
        end_ms = row["endpoint_audio_ms"]
        row.update(
            id=spec.case_id, group=spec.group, question_type=spec.question_type,
            truth_end_ms=annotation["turn_end_ms"],
            early=end_ms is not None and end_ms < annotation["turn_end_ms"] - config["evaluation"]["tolerance_ms"],
            targets=len(spec.targets),
            targets_hit=sum(normalize(term) in normalize(text) for term in spec.targets),
            text=text,
        )
        if spec.case_id in references:
            row.update(quality(references[spec.case_id], text))
        yield row


def summarize(rows):
    chars = sum(row.get("chars", 0) for row in rows)
    edits = sum(row.get("edits", 0) for row in rows)
    metrics = {
        "n": len(rows),
        "cer": edits / chars if chars else None,
        "chars": chars,
        "edits": edits,
        "rtf": sum(row["compute_ms"] for row in rows) / sum(row["audio_ms"] for row in rows),
    }
    for key in ("compute_ms", "finish_ms", "stop_to_final_ms"):
        values = [row[key] for row in rows if row.get(key) is not None]
        if values:
            metrics[f"{key}_p50"], metrics[f"{key}_p90"] = [
                round(float(np.percentile(values, percentile)), 3) for percentile in (50, 90)
            ]
    if rows and "status" in rows[0]:
        metrics.update(
            status_counts=dict(Counter(row["status"] for row in rows)),
            early_endpoints=sum(row["early"] for row in rows),
            targets_hit=sum(row["targets_hit"] for row in rows),
            targets=sum(row["targets"] for row in rows),
        )
    else:
        metrics["empty_predictions"] = sum(row["empty"] for row in rows)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--presets", nargs="+", choices=tuple(PRESETS), default=list(PRESETS))
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--senior-shards", type=Path, help="目录中的 3 个 SeniorTalk sentence_data test 分片")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.threads < 1 or args.output.exists():
        parser.error("线程数须为正数，输出须为新文件")

    clips = list(read_senior_clips(args.senior_shards)) if args.senior_shards else []
    report = {
        "host": platform.platform(),
        "python": platform.python_version(),
        "threads": args.threads,
        "scope": "non-realtime WAV replay, no microphone or TTS",
        "seniortalk_revision": SENIOR_REV if clips else None,
        "presets": {},
    }
    for name in args.presets:
        model = Zipformer(threads=args.threads, variant=PRESETS[name])
        model.warmup()
        turns = list(compare_turns(model))
        sentences = []
        for index, reference, samples, fmt in clips:
            prediction, timing = decode_sentence(model, samples, fmt)
            sentences.append({"id": index, **quality(reference, prediction), **timing})
        report["presets"][name] = {
            "model_id": model.model_id,
            "final_padding_ms": FINAL_PADDING_MS,
            "turn_summary": summarize(turns),
            "seniortalk_summary": summarize(sentences) if sentences else None,
            "turns": turns,
            "seniortalk": sentences,
        }
        print(name, json.dumps({k: report["presets"][name][k] for k in ("turn_summary", "seniortalk_summary")}),
              flush=True)
        del model
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8", newline="\n") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


if __name__ == "__main__":
    main()
