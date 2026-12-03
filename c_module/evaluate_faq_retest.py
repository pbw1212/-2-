"""同一批口语问句的原文、合成语音 ASR 转写与加噪 ASR 转写对照。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from a_module.module_a.asr import DEFAULT_ASR_MODEL, MODEL_ID, Zipformer
from a_module.module_a.audio import read_wav
from a_module.module_a.pcm import float_samples
from a_module.module_a.text_metrics import edit_distance, normalize

from .evaluate_faq import fit_stage2, measure, validate_cases
from .nlu import load_data


NOISE_SNR_DB = 8
NOISE_SEED = 20261203
CONDITIONS = ("clean_asr", "noisy_asr")


def add_noise(pcm, seed):
    samples = float_samples(pcm)
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal(samples.shape, dtype=np.float32)
    scale = np.linalg.norm(samples) / (np.linalg.norm(noise) * 10 ** (NOISE_SNR_DB / 20))
    mixture = samples + noise * scale
    gain = min(1.0, 0.99 / max(np.max(np.abs(mixture)), 1e-6))
    return np.rint(mixture * gain * 32768).astype("<i2").tobytes()


def transcribe(recognizer, pcm):
    stream = recognizer.stream()
    stream.push(pcm)
    return stream.finish()


def collect_transcripts(cases, wav_dir, recognizer):
    manifest = json.loads((wav_dir / "manifest.json").read_text(encoding="utf-8-sig"))
    sources = {row["id"]: row for row in manifest}
    if len(sources) != len(manifest) or set(sources) != {case["id"] for case in cases}:
        raise ValueError("评测样例和音频清单的 ID 不一致")
    rows = []
    for i, case in enumerate(cases):
        case_id = case["id"]
        source = sources[case_id]
        if source["text"] != case["text"] or source["wav"] != f"{case_id}.wav":
            raise ValueError(f"{case_id} 的题目或音频文件名与清单不一致")
        wav = wav_dir / source["wav"]
        if sha256(wav.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError(f"{case_id} 的音频校验失败")
        pcm = read_wav(wav)
        transcripts = {
            "clean_asr": transcribe(recognizer, pcm),
            "noisy_asr": transcribe(recognizer, add_noise(pcm, NOISE_SEED + i)),
        }
        reference = normalize(case["text"])
        rows.append({
            **case, "voice": source["voice"], "wav": source["wav"], "sha256": source["sha256"],
            "reference_characters": len(reference),
            "asr": {
                condition: {
                    "text": text,
                    "character_errors": edit_distance(reference, normalize(text)),
                }
                for condition, text in transcripts.items()
            },
        })
    return rows


def summarize_asr(rows, condition):
    total_characters = sum(row["reference_characters"] for row in rows)
    errors = sum(row["asr"][condition]["character_errors"] for row in rows)
    return {
        "samples": len(rows),
        "empty_transcripts": sum(not row["asr"][condition]["text"].strip() for row in rows),
        "changed_transcripts": sum(row["asr"][condition]["character_errors"] > 0 for row in rows),
        "character_errors": errors,
        "reference_characters": total_characters,
        "cer": round(errors / total_characters, 6),
    }


def evaluate_conditions(rows, methods):
    conditions = {"oral_text": rows}
    for condition in CONDITIONS:
        conditions[condition] = [{**row, "text": row["asr"][condition]["text"]} for row in rows]

    scores = {}
    for method, (index, fitted) in methods.items():
        results = {}
        for condition, cases in conditions.items():
            summary, details = measure(
                [(case, index.rank(case["text"])) for case in cases],
                fitted["min_score"], fitted["min_margin"],
            )
            results[condition] = {
                "summary": summary,
                "rows": {
                    case["id"]: {key: detail[key] for key in ("top_faq_id", "score", "status")}
                    for case, detail in zip(cases, details, strict=True)
                },
            }
        scores[method] = {**fitted, "conditions": results}
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wav-dir", type=Path, required=True)
    parser.add_argument("--pkuseg-model", type=Path, required=True)
    parser.add_argument("--asr-model", type=Path, default=DEFAULT_ASR_MODEL)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    entries = load_data("faq.json")
    splits = load_data("faq_retest.json")
    replays = [
        case for case in load_data("replay.json")["cases"] if case["expected"]["intent"] == "faq"
    ]
    validate_cases(entries, splits, replays)
    identities = [case["id"] for cases in splits.values() for case in cases]
    if len(set(identities)) != len(identities):
        parser.error("评测 ID 必须唯一")
    best, methods = fit_stage2(entries, splits["development"], args.pkuseg_model)
    recognizer = Zipformer(args.asr_model)
    rows = collect_transcripts(splits["test"], args.wav_dir, recognizer)
    output = {
        "metadata": {
            "faq_entries": len(entries),
            "development_texts": len(splits["development"]),
            "audio_source": "Windows offline synthesized Mandarin",
            "asr_model": MODEL_ID,
            "asr_hotwords": False,
            "faq_nlu_rewrites": False,
            "noise": {"kind": "white_gaussian", "snr_db": NOISE_SNR_DB, "seed": NOISE_SEED},
        },
        "pinyin_base": best,
        "asr_metrics": {condition: summarize_asr(rows, condition) for condition in CONDITIONS},
        "methods": evaluate_conditions(rows, methods),
        "cases": rows,
    }
    args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "pinyin_base": best,
        "asr_metrics": output["asr_metrics"],
        "methods": {
            name: {condition: result["summary"] for condition, result in method["conditions"].items()}
            for name, method in output["methods"].items()
        },
    }, ensure_ascii=False))


if __name__ == "__main__":
    main()
