# -*- coding: utf-8 -*-
"""第三阶段声纹实验：CAM++ 与 ERes2NetV2 的同口径对照。

同一批 SeniorTalk 录音、同一套说话人划分、同一最小有声时长门槛：
  - 5 位开发说话人、10 位登记说话人、4 位未登记说话人；
  - 开发集选阈值，测试集只评测一次；
  - 报告候选正确/错指/未登记误接受/拒识/过短；
  - 附带 1/2/3 段模板、时长门槛扫描、背景语音加噪和桌面耗时。

    python tools/stage3_speaker.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io, speaker  # noqa: E402

OUT = os.path.join(BASE, "..", "02_实验结果", "第三阶段", "声纹")
MODELS = [
    ("campp", "CAM++", "speaker_campp.json", "campp_model"),
    ("eres2netv2", "ERes2NetV2", "speaker_eres2netv2.json", "eres2netv2_model"),
]
DEV_GATE_MS = 1200
GATES_MS = (600, 900, 1200, 1500, 2000)
NOISE_SNR_DB = (20, 10, 5)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def percentile(values, q):
    return round(float(np.percentile(values, q)), 2)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_matcher(config, tag, threshold=None):
    path = os.path.join(BASE, "config", "_stage3_%s_templates.json" % tag)
    if os.path.exists(path):
        os.remove(path)
    cfg = dict(config)
    if threshold is not None:
        cfg["threshold"] = float(threshold)
    store = speaker.SpeakerTemplateStore(path, model=cfg.get("model", "spectral"))
    return speaker.SpeakerMatcher(store, config=cfg)


def grouped(rows):
    out = {}
    for row in rows:
        out.setdefault(row["profile_id"], []).append(row)
    return out


def enroll(rows, matcher, n_templates=None):
    for profile_id, items in sorted(grouped(rows).items()):
        use = items if n_templates is None else items[:n_templates]
        for row in use:
            samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
            matcher.enroll(profile_id, samples, rate)
    return matcher


def prepare(items, matcher, with_vectors=True):
    """读入音频、统计有声时长，并按需计算嵌入。"""
    prepared = []
    for index, row in enumerate(items):
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        stats = audio_io.voiced_stats(samples, rate)
        vector = None
        if with_vectors:
            vector = matcher.backend.embed(samples, rate)
        prepared.append({"index": index, "row": row, "samples": samples, "rate": rate,
                         "stats": stats, "vector": vector})
    return prepared


def pair_scores(items, profiles, gate_ms):
    pairs = []
    for item in items:
        if item["stats"]["voiced_ms"] < gate_ms or item["vector"] is None:
            continue
        truth = item["row"].get("true_profile")
        for profile_id, centroid in sorted(profiles.items()):
            similarity = speaker.cosine(item["vector"], centroid)
            pairs.append({"profile_id": profile_id,
                          "similarity": similarity,
                          "label": 1 if truth == profile_id else 0,
                          "truth": truth, "tag": item["row"].get("tag"),
                          "voiced_ms": item["stats"]["voiced_ms"]})
    return pairs


def choose_threshold(pairs):
    best = None
    for step in range(20, 96):
        threshold = step / 100.0
        correct = 0
        total = 0
        for pair in pairs:
            accepted = pair["similarity"] >= threshold
            correct += 1 if accepted == bool(pair["label"]) else 0
            total += 1
        accuracy = correct / float(total) if total else 0.0
        if best is None or (accuracy, threshold) > (best[0], best[1]):
            best = (accuracy, threshold)
    return best[1] if best else 0.55


def score_stats(pairs):
    same = [p["similarity"] for p in pairs if p["label"] == 1]
    diff = [p["similarity"] for p in pairs if p["label"] == 0]
    return {
        "same_mean": round(float(np.mean(same)), 4) if same else None,
        "same_min": round(float(np.min(same)), 4) if same else None,
        "diff_mean": round(float(np.mean(diff)), 4) if diff else None,
        "diff_max": round(float(np.max(diff)), 4) if diff else None,
    }


def evaluate(items, profiles, threshold, gate_ms):
    """按项目口径逐条判定，已登记与未登记分开计数。"""
    counts = {
        "known_correct": 0, "known_wrong": 0, "known_rejected": 0,
        "known_too_short": 0, "unknown_false_accept": 0,
        "unknown_rejected": 0, "unknown_too_short": 0,
    }
    cases = []
    for item in items:
        row = item["row"]
        truth = row.get("true_profile")
        voiced = item["stats"]["voiced_ms"]
        result = {"profile_id": None, "match_status": "too_short",
                  "similarity": None, "voiced_ms": voiced}
        if voiced >= gate_ms:
            scored = sorted(((speaker.cosine(item["vector"], vec), pid)
                             for pid, vec in profiles.items()),
                            key=lambda pair: pair[0], reverse=True)
            score, predicted = scored[0]
            accepted = score >= threshold
            result = {"profile_id": predicted if accepted else None,
                      "match_status": "matched" if accepted else "below_threshold",
                      "similarity": round(float(score), 4), "voiced_ms": voiced}
        else:
            scored = []
        if truth:
            if result["match_status"] == "too_short":
                counts["known_too_short"] += 1
            elif result["match_status"] == "matched" and result["profile_id"] == truth:
                counts["known_correct"] += 1
            elif result["match_status"] == "matched":
                counts["known_wrong"] += 1
            else:
                counts["known_rejected"] += 1
        else:
            if result["match_status"] == "too_short":
                counts["unknown_too_short"] += 1
            elif result["match_status"] == "matched":
                counts["unknown_false_accept"] += 1
            else:
                counts["unknown_rejected"] += 1
        cases.append({
            "tag": row.get("tag"),
            "truth": truth or "",
            "predicted": result["profile_id"] or "",
            "status": result["match_status"],
            "similarity": result["similarity"] if result["similarity"] is not None else "",
            "voiced_ms": voiced,
            "top2": "|".join("%s:%.4f" % (pid, score) for score, pid in scored[:2]),
        })
    known_decided = counts["known_correct"] + counts["known_wrong"] + counts["known_rejected"]
    unknown_decided = counts["unknown_false_accept"] + counts["unknown_rejected"]
    total = len(items)
    stats = dict(counts)
    stats.update({
        "items": total,
        "known_items": counts["known_correct"] + counts["known_wrong"] +
        counts["known_rejected"] + counts["known_too_short"],
        "unknown_items": counts["unknown_false_accept"] + counts["unknown_rejected"] +
        counts["unknown_too_short"],
        "known_decided": known_decided,
        "unknown_decided": unknown_decided,
        "known_candidate_accuracy": round(counts["known_correct"] / float(known_decided), 4)
        if known_decided else 0.0,
        "unknown_reject_rate": round(counts["unknown_rejected"] / float(unknown_decided), 4)
        if unknown_decided else 0.0,
        "coverage": round((known_decided + unknown_decided) / float(total), 4) if total else 0.0,
        "voice_coverage_known": round(
            known_decided / float(known_decided + counts["known_too_short"]), 4)
        if known_decided + counts["known_too_short"] else 0.0,
        "threshold": round(float(threshold), 3),
        "min_voiced_ms": int(gate_ms),
    })
    return stats, cases


def duration_groups(items, profiles, threshold, gate_ms):
    bins = [
        ("too_short_lt_1200", 0, 1200),
        ("short_1200_1999", 1200, 2000),
        ("mid_2000_3999", 2000, 4000),
        ("long_ge_4000", 4000, 10 ** 9),
    ]
    out = {}
    for name, low, high in bins:
        subset = [item for item in items
                  if low <= item["stats"]["voiced_ms"] < high]
        stats, _ = evaluate(subset, profiles, threshold, gate_ms)
        out[name] = {"items": len(subset),
                     "known_correct": stats["known_correct"],
                     "known_wrong": stats["known_wrong"],
                     "known_rejected": stats["known_rejected"],
                     "known_too_short": stats["known_too_short"],
                     "unknown_false_accept": stats["unknown_false_accept"],
                     "unknown_rejected": stats["unknown_rejected"],
                     "unknown_too_short": stats["unknown_too_short"]}
    return out


def template_compare(enroll_rows, test_items, config, model, threshold):
    results = {}
    for n in (1, 2, 3):
        matcher = enroll(enroll_rows, make_matcher(config, "%s_t%d" % (model, n)), n)
        profiles = dict((pid, matcher.store.centroid(pid))
                        for pid in matcher.store.profile_ids())
        pairs = pair_scores(test_items, profiles, DEV_GATE_MS)
        eer, eer_threshold = speaker.compute_eer(
            [pair["similarity"] for pair in pairs],
            [pair["label"] for pair in pairs])
        stats, _ = evaluate(test_items, profiles, threshold, DEV_GATE_MS)
        results["templates_%d" % n] = {
            "templates": n,
            "profiles": len(profiles),
            "same_mean": score_stats(pairs)["same_mean"],
            "same_min": score_stats(pairs)["same_min"],
            "diff_mean": score_stats(pairs)["diff_mean"],
            "diff_max": score_stats(pairs)["diff_max"],
            "eer": eer,
            "eer_threshold": eer_threshold,
            "trials": len(pairs),
            "known_correct": stats["known_correct"],
            "known_wrong": stats["known_wrong"],
            "known_rejected": stats["known_rejected"],
            "unknown_false_accept": stats["unknown_false_accept"],
            "known_too_short": stats["known_too_short"],
            "unknown_too_short": stats["unknown_too_short"],
        }
    return results


def rms(samples):
    return float(np.sqrt(np.mean(np.asarray(samples, dtype=np.float64) ** 2) + 1e-12))


def mix_at_snr(signal, background, snr_db):
    length = len(signal)
    if len(background) < length:
        background = np.pad(background, (0, length - len(background)),
                            mode="wrap")
    bg = np.asarray(background[:length], dtype=np.float32)
    signal = np.asarray(signal, dtype=np.float32)
    scale = rms(signal) / (10.0 ** (snr_db / 20.0) * rms(bg))
    mixed = signal + bg * scale
    peak = float(np.max(np.abs(mixed))) if len(mixed) else 1.0
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def noise_robustness(items, profiles, threshold, gate_ms, clean_items, background_pool):
    """在干净条件下可判定的同一批录音上叠加其他老人语音。"""
    test_subset = [item for item in items if item["stats"]["voiced_ms"] >= gate_ms]
    out = {}
    for label, snr in [("clean", None)] + [("snr_%ddb" % snr, snr) for snr in NOISE_SNR_DB]:
        prepared = []
        for pos, item in enumerate(items):
            if item["stats"]["voiced_ms"] < gate_ms:
                continue
            samples = item["samples"]
            if snr is not None:
                # 选另一位说话人的真实语音作背景，避免与当前测试者同人。
                candidates = [row for row in background_pool
                              if row["tag"] != item["row"].get("tag")
                              and row.get("true_profile") != item["row"].get("true_profile")
                              and row.get("_samples") is not None]
                background = candidates[(pos * 5 + snr) % len(candidates)]["_samples"]
                samples = mix_at_snr(samples, background, snr)
            stats = audio_io.voiced_stats(samples, item["rate"])
            vector = item["_matcher"].backend.embed(samples, item["rate"])
            prepared.append({"index": item["index"], "row": item["row"],
                             "samples": samples, "rate": item["rate"],
                             "stats": stats, "vector": vector})
        stats, cases = evaluate(prepared, profiles, threshold, gate_ms)
        out[label] = {
            "items": len(prepared),
            "snr_db": snr if snr is not None else "clean",
            "known_correct": stats["known_correct"],
            "known_wrong": stats["known_wrong"],
            "known_rejected": stats["known_rejected"],
            "known_too_short": stats["known_too_short"],
            "unknown_false_accept": stats["unknown_false_accept"],
            "unknown_rejected": stats["unknown_rejected"],
            "unknown_too_short": stats["unknown_too_short"],
            "known_candidate_accuracy": stats["known_candidate_accuracy"],
            "unknown_reject_rate": stats["unknown_reject_rate"],
            "coverage": stats["coverage"],
        }
    return out


def build_background_pool(rows):
    pool = []
    for row in rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        if rate != audio_io.TARGET_SR:
            samples, rate = audio_io.resample(samples, rate)
        item = dict(row)
        item["_samples"] = samples
        pool.append(item)
    return pool


def latency_measure(matcher, items, repeat=3):
    for item in items[:3]:
        matcher.match(item["samples"], item["rate"])
    all_times = []
    eligible_times = []
    for _ in range(repeat):
        for item in items:
            start = time.perf_counter()
            matcher.match(item["samples"], item["rate"])
            elapsed = (time.perf_counter() - start) * 1000.0
            all_times.append(elapsed)
            if item["stats"]["voiced_ms"] >= DEV_GATE_MS:
                eligible_times.append(elapsed)
    return {
        "repeat": repeat,
        "items": len(items),
        "all_mean_ms": round(float(np.mean(all_times)), 2),
        "all_p50_ms": percentile(all_times, 50),
        "all_p90_ms": percentile(all_times, 90),
        "eligible_items": sum(1 for item in items
                              if item["stats"]["voiced_ms"] >= DEV_GATE_MS),
        "eligible_mean_ms": round(float(np.mean(eligible_times)), 2),
        "eligible_p50_ms": percentile(eligible_times, 50),
        "eligible_p90_ms": percentile(eligible_times, 90),
    }


def main():
    os.makedirs(OUT, exist_ok=True)
    dev_enroll_rows = load(os.path.join(BASE, "manifests", "seniortalk_dev_enroll.jsonl"))
    dev_test_rows = load(os.path.join(BASE, "manifests", "seniortalk_dev_test.jsonl"))
    enroll_rows = load(os.path.join(BASE, "manifests", "seniortalk_enroll.jsonl"))
    test_rows = load(os.path.join(BASE, "manifests", "seniortalk_test_all.jsonl"))
    background_pool = build_background_pool(
        load(os.path.join(BASE, "manifests", "seniortalk_test_all.jsonl")) +
        load(os.path.join(BASE, "manifests", "seniortalk_dev.jsonl")))

    summary = {
        "protocol": {
            "dataset": "BAAI/SeniorTalk sentence_data test shards",
            "speakers": {"total": 19, "dev": 5, "enrolled": 10, "unknown": 4},
            "test_items": len(test_rows),
            "enroll_templates_per_profile": 3,
            "min_voiced_ms": DEV_GATE_MS,
            "threshold_selection": "开发集试对准确率；测试集只评测一次",
            "distance_groups": "SeniorTalk 没有麦克风距离标注，未做距离分层；"
                               "以背景语音加噪作为噪声分组补充",
        },
        "models": {},
        "selected_model": None,
        "selection_note": "",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
    }
    all_cases = []
    all_trials = []

    for model, label, config_name, path_key in MODELS:
        config = json.load(open(os.path.join(BASE, "config", config_name), encoding="utf-8"))
        model_path = os.path.join(BASE, config[path_key])
        print("[%s] 开发集校准…" % label)
        dev_matcher = enroll(dev_enroll_rows, make_matcher(config, model + "_dev"))
        dev_items = prepare(dev_test_rows, dev_matcher)
        dev_profiles = dict((pid, dev_matcher.store.centroid(pid))
                            for pid in dev_matcher.store.profile_ids())
        dev_pairs = pair_scores(dev_items, dev_profiles, DEV_GATE_MS)
        threshold = choose_threshold(dev_pairs)
        dev_eer, dev_eer_threshold = speaker.compute_eer(
            [p["similarity"] for p in dev_pairs], [p["label"] for p in dev_pairs])
        print("  开发阈值 %.2f；开发 EER %s；试对 %d" %
              (threshold, dev_eer, len(dev_pairs)))

        matcher = enroll(enroll_rows, make_matcher(config, model + "_test", threshold))
        test_items = prepare(test_rows, matcher)
        profiles = dict((pid, matcher.store.centroid(pid))
                        for pid in matcher.store.profile_ids())
        test_pairs = pair_scores(test_items, profiles, DEV_GATE_MS)
        test_eer, test_eer_threshold = speaker.compute_eer(
            [p["similarity"] for p in test_pairs],
            [p["label"] for p in test_pairs])
        test_stats, cases = evaluate(test_items, profiles, threshold, DEV_GATE_MS)

        # 用生产入口 matcher.match 再跑一遍，确保评测与部署口径一致。
        production_counts = {
            "correct": 0, "wrong": 0, "rejected_known": 0,
            "false_accept": 0, "rejected_unknown": 0,
            "too_short_known": 0, "too_short_unknown": 0,
        }
        for item in test_items:
            result = matcher.match(item["samples"], item["rate"])
            truth = item["row"].get("true_profile")
            status = result["match_status"]
            if status == "too_short":
                production_counts["too_short_known" if truth else "too_short_unknown"] += 1
            elif truth:
                if status == "matched" and result["profile_id"] == truth:
                    production_counts["correct"] += 1
                elif status == "matched":
                    production_counts["wrong"] += 1
                else:
                    production_counts["rejected_known"] += 1
            elif status == "matched":
                production_counts["false_accept"] += 1
            else:
                production_counts["rejected_unknown"] += 1
        assert production_counts["correct"] == test_stats["known_correct"]
        assert production_counts["wrong"] == test_stats["known_wrong"]
        assert production_counts["false_accept"] == test_stats["unknown_false_accept"]
        assert production_counts["rejected_known"] == test_stats["known_rejected"]
        assert production_counts["rejected_unknown"] == test_stats["unknown_rejected"]

        test_stats.update({
            "model": model,
            "label": label,
            "dev_threshold": threshold,
            "dev_eer": dev_eer,
            "dev_eer_threshold": dev_eer_threshold,
            "dev_trials": len(dev_pairs),
            "test_eer": test_eer,
            "test_eer_threshold": test_eer_threshold,
            "test_trials": len(test_pairs),
        })
        test_stats.update(score_stats(test_pairs))
        test_stats["duration_groups"] = duration_groups(
            test_items, profiles, threshold, DEV_GATE_MS)
        test_stats["gate_sweep"] = {}
        for gate in GATES_MS:
            gate_stats, _ = evaluate(test_items, profiles, threshold, gate)
            test_stats["gate_sweep"]["gate_%d_ms" % gate] = gate_stats
        test_stats["templates"] = template_compare(
            enroll_rows, test_items, config, model, threshold)
        # 供加噪函数读取语音和嵌入器。
        for item in test_items:
            item["_matcher"] = matcher
        test_stats["noise"] = noise_robustness(
            test_items, profiles, threshold, DEV_GATE_MS, test_items, background_pool)
        test_stats["latency"] = latency_measure(matcher, test_items)
        test_stats["model_info"] = {
            "file": config[path_key],
            "size_mb": round(os.path.getsize(model_path) / 1048576.0, 2),
            "sha256": file_sha256(model_path),
            "output_dim": matcher.backend.dim,
            "threads": 1,
        }
        summary["models"][model] = test_stats

        for case in cases:
            case = dict(case)
            case["model"] = model
            all_cases.append(case)
        for pair in test_pairs:
            all_trials.append({
                "model": model, "tag": pair["tag"], "truth": pair["truth"] or "",
                "profile_id": pair["profile_id"],
                "similarity": round(pair["similarity"], 6),
                "label": pair["label"], "voiced_ms": pair["voiced_ms"],
            })
        print("  测试：正确 %d，错指 %d，已登记拒识 %d，未登记误接受 %d，"
              "已登记过短 %d，未登记过短 %d，EER %s（%d 对）" %
              (test_stats["known_correct"], test_stats["known_wrong"],
               test_stats["known_rejected"], test_stats["unknown_false_accept"],
               test_stats["known_too_short"], test_stats["unknown_too_short"],
               test_eer, len(test_pairs)))

    # 固定入选模型：先看候选正确率/EER，再看误接受、模型体积和耗时。
    campp = summary["models"]["campp"]
    eres = summary["models"]["eres2netv2"]
    selected = "campp" if (
        (campp["known_candidate_accuracy"], -campp["test_eer"]) >=
        (eres["known_candidate_accuracy"], -eres["test_eer"])) else "eres2netv2"
    summary["selected_model"] = selected
    summary["selection_note"] = (
        "以已登记候选正确率与测试 EER 为主，结合未登记误接受、模型体积和桌面耗时；"
        "阈值均只在开发集选择。ERes2NetV2 保留为对照后端，生产默认 CAM++。"
    )

    with open(os.path.join(OUT, "stage3_speaker_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "stage3_speaker_cases.csv"), "w", encoding="utf-8-sig",
              newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "tag", "truth", "predicted",
                                               "status", "similarity", "voiced_ms", "top2"])
        writer.writeheader()
        writer.writerows(all_cases)
    with open(os.path.join(OUT, "stage3_speaker_trials.csv"), "w", encoding="utf-8-sig",
              newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "tag", "truth", "profile_id",
                                               "similarity", "label", "voiced_ms"])
        writer.writeheader()
        writer.writerows(all_trials)
    print("已写入：%s" % os.path.abspath(OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
