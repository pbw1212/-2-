# -*- coding: utf-8 -*-
"""开发集校准声纹阈值，测试集报告 EER、候选与拒识。

开发集与测试集说话人不重叠。阈值用开发集的“测试句 × 各档案”全部试对来选，
测试集重新登记后只做一次评测。

    python tools/calibrate_speaker.py \
        --dev-enroll manifests/seniortalk_dev_enroll.jsonl \
        --dev-test manifests/seniortalk_dev_test.jsonl \
        --test-enroll manifests/seniortalk_enroll.jsonl \
        --test manifests/seniortalk_test_all.jsonl \
        --config config/speaker_campp.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io, speaker  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build(config):
    templates = config.get("templates_path") or os.path.join(BASE, "config", "calib_templates.json")
    if os.path.exists(templates):
        os.remove(templates)
    store = speaker.SpeakerTemplateStore(templates)
    return speaker.SpeakerMatcher(store, config=config)


def enroll(matcher, rows):
    for row in rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        matcher.enroll(row["profile_id"], samples, rate)


def trials(matcher, rows):
    """返回 (相似度, 是否同人, 真值, 预测, 行) 的全部试对。"""
    out = []
    for row in rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        stats = audio_io.voiced_stats(samples, rate)
        if stats["voiced_ms"] < matcher.config["min_voiced_ms"]:
            out.append((None, None, row.get("true_profile"), None, row))
            continue
        vector = matcher.backend.embed(samples, rate)
        for pid in matcher.store.profile_ids():
            centroid = matcher.store.centroid(pid)
            if centroid is None:
                continue
            out.append((speaker.cosine(vector, centroid), pid == row.get("true_profile"),
                        row.get("true_profile"), pid, row))
    return out


def accuracy_at(trials_rows, threshold):
    correct = total = 0
    for sim, same, _, _, _ in trials_rows:
        if sim is None:
            continue
        accepted = sim >= threshold
        correct += 1 if accepted == bool(same) else 0
        total += 1
    return correct / float(total) if total else 0.0


def choose_threshold(trials_rows):
    best = None
    for step in range(20, 96):
        threshold = step / 100.0
        acc = accuracy_at(trials_rows, threshold)
        if best is None or (acc, threshold) > (best[0], best[1]):
            best = (acc, threshold)
    return best[1]


def eer_of(trials_rows):
    same = [s for s, t, _, _, _ in trials_rows if t and s is not None]
    diff = [s for s, t, _, _, _ in trials_rows if t is False and s is not None]
    if not same or not diff:
        return None, None
    scores = np.array(same + diff)
    labels = np.array([1] * len(same) + [0] * len(diff))
    return speaker.compute_eer(scores, labels)


def evaluate(matcher, rows, threshold):
    trials_rows = trials(matcher, rows)
    same = [s for s, t, _, _, _ in trials_rows if t and s is not None]
    diff = [s for s, t, _, _, _ in trials_rows if t is False and s is not None]
    eer, eer_th = eer_of(trials_rows)

    correct = wrong = false_accept = rejected = too_short = 0
    for row in rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        result = matcher.match(samples, rate)
        truth = row.get("true_profile")
        if result["match_status"] == "too_short":
            too_short += 1
            continue
        accepted = result["match_status"] == "matched" and result["similarity"] >= threshold
        if truth:
            if accepted and result["profile_id"] == truth:
                correct += 1
            elif accepted:
                wrong += 1
            else:
                rejected += 1
        elif accepted:
            false_accept += 1
    total = correct + wrong + false_accept + rejected
    decided = total
    return {
        "threshold": round(threshold, 3),
        "items": len(rows),
        "decided": decided,
        "correct": correct, "wrong_person": wrong,
        "false_accept": false_accept, "rejected": rejected,
        "too_short": too_short,
        # 正确候选数 / 进入判定的条数；too_short 与未进入判定的条目单独统计，
        # 避免旧版用 (correct - false_accept) / total 得到大于 1 的错误口径。
        "accuracy": round(correct / float(decided), 4) if decided else 0.0,
        "coverage": round(decided / float(len(rows)), 4) if rows else 0.0,
        "same_mean": round(float(np.mean(same)), 4) if same else None,
        "same_min": round(float(np.min(same)), 4) if same else None,
        "diff_mean": round(float(np.mean(diff)), 4) if diff else None,
        "diff_max": round(float(np.max(diff)), 4) if diff else None,
        "eer": eer, "eer_threshold": eer_th,
        "trials": len(same) + len(diff),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dev-enroll", required=True)
    parser.add_argument("--dev-test", required=True)
    parser.add_argument("--test-enroll", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--config", default=os.path.join(BASE, "config", "speaker_campp.json"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    config = json.load(open(args.config, encoding="utf-8"))
    dev_matcher = build(config)
    enroll(dev_matcher, load(args.dev_enroll))
    dev_trials = trials(dev_matcher, load(args.dev_test))
    threshold = choose_threshold(dev_trials)
    dev_eer, dev_eer_th = eer_of(dev_trials)
    same = [s for s, t, _, _, _ in dev_trials if t and s is not None]
    diff = [s for s, t, _, _, _ in dev_trials if t is False and s is not None]
    print("开发集阈值 %.2f（开发 EER %s）；同人 %.2f–%.2f，异人 %.2f–%.2f"
          % (threshold, dev_eer, min(same), max(same), min(diff), max(diff)))

    test_matcher = build(config)
    enroll(test_matcher, load(args.test_enroll))
    final = evaluate(test_matcher, load(args.test), threshold)
    final.update({"model": config.get("model"), "dev_threshold": threshold})
    print("测试集：%s" % final)

    out = args.out or os.path.join(BASE, "..", "02_实验结果", "声纹",
                                   "%s_calibrated.json" % config.get("model"))
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(final, f, ensure_ascii=False, indent=2)
    print("已写入：%s" % out)


if __name__ == "__main__":
    main()
