# -*- coding: utf-8 -*-
"""声音事件检测：滑窗打分、候选合并与时间轴输出（第二阶段·事件支路）。

默认后端是按能量、谱质心和谱平坦度写的可解释检测器，用来在没有 YAMNet
权重时把窗口、合并、时间窗和评测跑通；YAMNet 后端按同一接口接入，换后端
不影响事件结构和下游消费方式。
"""
from __future__ import annotations

import numpy as np

from . import audio_io

CLASSES = ("cough", "throat_clear")
CLASS_LABELS = {"cough": "咳嗽", "throat_clear": "清嗓"}

DEFAULT_CONFIG = {
    "model": "heuristic",
    "threshold": 0.45,
    "thresholds": {},
    "window_ms": 960,
    "hop_ms": 480,
    "merge_gap_ms": 520,
    "min_event_ms": 100,
    "yamnet_model": "",
}


class BaseScorer(object):
    name = "base"
    classes = CLASSES

    def score(self, samples, rate=audio_io.TARGET_SR):
        """返回 (窗口数, 类别数) 的分数矩阵，取值 0~1。"""
        raise NotImplementedError


class FrameScorer(BaseScorer):
    """按帧算能量、谱平坦度和频带能量比，再聚合成窗口分数。

    语音谐波强、谱平坦度低；咳嗽和清嗓是宽带噪声爆发，平坦度高、能量突出。
    咳嗽能量偏 150–1200 Hz，清嗓偏 1200–3500 Hz，用频带占比区分两类。
    """

    name = "heuristic"

    def __init__(self, frame_ms=96, rel_db=2.0, pitch_lo=60.0, pitch_hi=400.0,
                 low_band=(150.0, 1200.0), mid_band=(1200.0, 3500.0)):
        self.frame_ms = frame_ms
        self.rel_db = rel_db
        self.pitch_lo = pitch_lo
        self.pitch_hi = pitch_hi
        self.low_band = low_band
        self.mid_band = mid_band

    def _frame_features(self, samples, rate):
        frames = audio_io.frame(samples, rate, win_ms=self.frame_ms,
                                hop_ms=max(10, self.frame_ms // 2))
        win = frames.shape[1]
        db = audio_io.energy_db(frames)
        spec = np.abs(np.fft.rfft(frames * np.hamming(win), n=512)) ** 2 + 1e-12
        freqs = np.fft.rfftfreq(512, 1.0 / rate)
        flat = np.exp(np.mean(np.log(spec), axis=1)) / np.mean(spec, axis=1)
        low = spec[:, (freqs >= self.low_band[0]) & (freqs < self.low_band[1])].sum(axis=1)
        mid = spec[:, (freqs >= self.mid_band[0]) & (freqs < self.mid_band[1])].sum(axis=1)
        total = spec[:, (freqs >= 100.0) & (freqs < min(8000.0, rate / 2))].sum(axis=1) + 1e-12
        # 归一化自相关峰值：语音有周期，噪声爆发没有
        ac_spec = np.abs(np.fft.rfft(frames * np.hamming(win), n=1024)) ** 2
        ac = np.fft.irfft(ac_spec, n=1024)[:, :win]
        ac = ac / (ac[:, :1] + 1e-9)
        lag_lo = max(1, int(rate / self.pitch_hi))
        lag_hi = min(win - 1, int(rate / self.pitch_lo))
        harmonicity = ac[:, lag_lo:lag_hi].max(axis=1) if lag_hi > lag_lo else np.zeros(len(db))
        return db, flat, low / total, mid / total, harmonicity

    def score(self, samples, rate=audio_io.TARGET_SR):
        win = max(1, int(rate * 0.96))
        hop = max(1, int(rate * 0.48))
        if len(samples) < win:
            samples = np.pad(samples, (0, win - len(samples)))
        n = 1 + max(0, (len(samples) - win) // hop)
        db, flat, low_ratio, mid_ratio, harmonicity = self._frame_features(samples, rate)
        floor = float(np.median(db)) if len(db) else -100.0
        hop_samples = max(1, int(rate * (self.frame_ms // 2) / 1000.0))
        out = np.zeros((n, len(CLASSES)), dtype=float)
        for k in range(n):
            a = k * hop
            b = a + win
            lo = a // hop_samples
            hi = min(len(db), b // hop_samples + 1)
            if hi <= lo:
                continue
            idx = lo + int(np.argmax(db[lo:hi]))
            rel = db[idx] - floor
            level = _clip01((rel - self.rel_db) / 10.0)
            eventness = _clip01((0.55 - harmonicity[idx]) / 0.35)
            cough = level * eventness * _clip01((low_ratio[idx] - 0.45) / 0.35)
            clear = level * eventness * _clip01((mid_ratio[idx] - 0.45) / 0.35)
            out[k, 0] = min(1.0, cough)
            out[k, 1] = min(1.0, clear)
        return out


class YamnetScorer(BaseScorer):
    """YAMNet 后端：读取本地 .tflite，按类别索引取咳嗽与清嗓分数。

    YAMNet 输入为 0.975 s、16 kHz 单声道；类别索引从 yamnet_class_map.csv 查，
    在配置里给 cough_index / throat_index，避免把类别顺序写死在代码里。
    """

    name = "yamnet"

    def __init__(self, model_path, cough_index, throat_index):
        if not model_path:
            raise RuntimeError("未配置 YAMNet 模型路径")
        import tensorflow as tf  # 延迟导入，普通流程不加载
        self._tf = tf
        self.interpreter = tf.lite.Interpreter(model_path=model_path)
        self.interpreter.allocate_tensors()
        self.input_detail = self.interpreter.get_input_details()[0]
        self.output_index = self.interpreter.get_output_details()[0]["index"]
        self.input_index = self.input_detail["index"]
        self.input_shape = [d if d > 0 else 15600 for d in self.input_detail["shape"]]
        self.cough_index = int(cough_index)
        self.throat_index = int(throat_index)

    def score_all(self, samples, rate=audio_io.TARGET_SR):
        """返回每个窗口在全部 AudioSet 类别上的最高分，便于诊断与对比。"""
        win = int(0.975 * rate)
        hop = int(0.48 * rate)
        if len(samples) < win:
            samples = np.pad(samples, (0, win - len(samples)))
        n = 1 + max(0, (len(samples) - win) // hop)
        rows = []
        for k in range(n):
            chunk = samples[k * hop:k * hop + win].astype(np.float32)
            self.interpreter.set_tensor(self.input_index, chunk.reshape(self.input_shape))
            self.interpreter.invoke()
            scores = np.squeeze(self.interpreter.get_tensor(self.output_index))
            if scores.ndim == 1:
                scores = scores[None, :]
            rows.append(scores.max(axis=0))
        return np.asarray(rows)

    def score(self, samples, rate=audio_io.TARGET_SR):
        all_scores = self.score_all(samples, rate)
        out = np.zeros((all_scores.shape[0], len(CLASSES)), dtype=float)
        out[:, 0] = all_scores[:, self.cough_index]
        out[:, 1] = all_scores[:, self.throat_index]
        return out


def _clip01(x):
    return float(min(1.0, max(0.0, x)))


def frame_harmonicity(frames, rate=audio_io.TARGET_SR, pitch_lo=60.0, pitch_hi=400.0):
    """归一化自相关峰值，语音高、噪声爆发低。"""
    n = frames.shape[1]
    spec = np.abs(np.fft.rfft(frames * np.hamming(n), n=1024)) ** 2
    ac = np.fft.irfft(spec, n=1024)[:, :n]
    ac = ac / (ac[:, :1] + 1e-9)
    lo = max(1, int(rate / pitch_hi))
    hi = min(n - 1, int(rate / pitch_lo))
    if hi <= lo:
        return np.zeros(len(frames))
    return ac[:, lo:hi].max(axis=1)


class SoundEventDetector(object):
    def __init__(self, scorer=None, config=None):
        self.config = dict(DEFAULT_CONFIG)
        self.config.update(config or {})
        self.scorer = scorer or self._make_scorer(self.config)

    def _make_scorer(self, config):
        if config.get("model") == "yamnet":
            return YamnetScorer(config.get("yamnet_model"), config.get("cough_index", 0),
                                config.get("throat_index", 1))
        return FrameScorer()

    def detect(self, samples, rate=audio_io.TARGET_SR, turn_id=0):
        scores = self.scorer.score(samples, rate)
        return self.detect_from_scores(scores, samples, rate, turn_id)

    def detect_from_scores(self, scores, samples, rate=audio_io.TARGET_SR, turn_id=0):
        """用已算好的窗口分数执行阈值、边界细化和合并。

        第三阶段在开发集上对合并参数做网格搜索时，YAMNet 推理只需跑一次，
        搜索过程与生产入口共用这一段逻辑，避免评测与部署口径不一致。
        """
        threshold = float(self.config["threshold"])
        thresholds = self.config.get("thresholds") or {}
        win_ms = int(self.config["window_ms"])
        hop_ms = int(self.config["hop_ms"])
        gap_ms = int(self.config["merge_gap_ms"])
        min_ms = int(self.config["min_event_ms"])
        total_ms = int(len(samples) * 1000 / rate)

        events = []
        for ci, name in enumerate(CLASSES):
            class_threshold = float(thresholds.get(name, threshold))
            active = np.where(scores[:, ci] >= class_threshold)[0]
            intervals = []
            for k in active:
                start = int(k * hop_ms)
                end = min(total_ms, start + win_ms)
                if self.config.get("refine", True):
                    start, end = self._refine(samples, rate, start, end)
                if end - start >= min_ms:
                    intervals.append([start, end, float(scores[k, ci])])
            if not intervals:
                continue
            intervals.sort(key=lambda x: x[0])
            merged = [intervals[0]]
            for cur in intervals[1:]:
                if cur[0] - merged[-1][1] <= gap_ms:
                    merged[-1][1] = max(merged[-1][1], cur[1])
                    merged[-1][2] = max(merged[-1][2], cur[2])
                else:
                    merged.append(cur)
            for start, end, score in merged:
                events.append({
                    "type": name,
                    "label": CLASS_LABELS.get(name, name),
                    "start_ms": int(start),
                    "end_ms": int(end),
                    "score": round(float(score), 4),
                })
        events.sort(key=lambda e: (e["start_ms"], e["type"]))
        return {
            "turn_id": int(turn_id),
            "model": self.scorer.name,
            "threshold": threshold,
            "thresholds": dict((name, float(thresholds.get(name, threshold)))
                               for name in CLASSES),
            "window_ms": win_ms,
            "hop_ms": hop_ms,
            "events": events,
            "window_count": int(scores.shape[0]),
        }

    @staticmethod
    def _refine(samples, rate, start_ms, end_ms):
        """在一个窗口内找到最像事件的连续帧，收紧起止边界。"""
        frames = audio_io.frame(samples, rate, win_ms=25, hop_ms=10)
        db = audio_io.energy_db(frames)
        harm = frame_harmonicity(frames, rate)
        floor = float(np.median(db)) if len(db) else -100.0
        lo = max(0, int(start_ms / 10))
        hi = min(len(db), int(end_ms / 10))
        if hi <= lo:
            return start_ms, end_ms
        mask = (db[lo:hi] > floor + 6.0) & (harm[lo:hi] < 0.5)
        cand = np.where(mask)[0]
        if len(cand) == 0:
            return start_ms, end_ms
        peak = int(cand[int(np.argmax(db[lo + cand]))])
        a = peak
        while a > 0 and (mask[a - 1] or (a >= 2 and mask[a - 2])):
            a -= 1
        b = peak
        while b < len(mask) - 1 and (mask[b + 1] or (b + 2 < len(mask) and mask[b + 2])):
            b += 1
        # 尾部 hangover：能量衰减到地板以上 3 dB 内仍算事件，避免提前截断
        quiet = 0
        j = b + 1
        while j < len(mask) and j <= b + 30:
            if db[lo + j] > floor + 1.0:
                quiet = 0
                b = j
            else:
                quiet += 1
                if quiet >= 10:
                    break
            j += 1
        total_ms = int(len(samples) * 1000 / rate)
        new_start = int((lo + a) * 10)
        new_end = min(total_ms, int((lo + b) * 10 + 60))
        if new_end - new_start < 100:
            new_end = min(total_ms, new_start + 120)
        return new_start, new_end


def match_events(events, annotations, tolerance_ms=500):
    """按时间重叠与容差匹配事件与人工标注，返回 tp/fp/fn。"""
    used = [False] * len(annotations)
    tp, fp = 0, 0
    for ev in events:
        hit = False
        for i, ann in enumerate(annotations):
            if used[i] or ann["type"] != ev["type"]:
                continue
            if ev["start_ms"] <= ann["end_ms"] + tolerance_ms and \
                    ann["start_ms"] <= ev["end_ms"] + tolerance_ms:
                used[i] = True
                tp += 1
                hit = True
                break
        if not hit:
            fp += 1
    fn = sum(1 for i, ann in enumerate(annotations) if not used[i])
    return tp, fp, fn


def evaluate_clips(items, detector):
    """片段级评测：每条片段只含一种声音，统计查准、查全和 F1。"""
    stats = dict((c, {"tp": 0, "fp": 0, "fn": 0}) for c in CLASSES)
    rows = []
    for item in items:
        payload = detector.detect(item["samples"], item.get("rate", audio_io.TARGET_SR))
        found = [e["type"] for e in payload["events"]]
        truth = item.get("label")
        for c in CLASSES:
            if truth == c:
                if c in found:
                    stats[c]["tp"] += 1
                else:
                    stats[c]["fn"] += 1
            elif c in found:
                stats[c]["fp"] += 1
        rows.append({"tag": item.get("tag"), "label": truth, "found": found})
    summary = {}
    for c, s in stats.items():
        p = s["tp"] / float(s["tp"] + s["fp"]) if (s["tp"] + s["fp"]) else 0.0
        r = s["tp"] / float(s["tp"] + s["fn"]) if (s["tp"] + s["fn"]) else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) else 0.0
        summary[c] = {"precision": round(p, 3), "recall": round(r, 3),
                      "f1": round(f1, 3), **s}
    return summary, rows


def evaluate_timeline(items, detector, tolerance_ms=500):
    """连续录音：按时间容差匹配，统计漏报、误报和每分钟误报。"""
    rows = []
    totals = {"tp": 0, "fp": 0, "fn": 0, "duration_s": 0.0}
    for item in items:
        payload = detector.detect(item["samples"], item.get("rate", audio_io.TARGET_SR))
        tp, fp, fn = match_events(payload["events"], item.get("annotations", []),
                                  tolerance_ms)
        duration_s = len(item["samples"]) / float(item.get("rate", audio_io.TARGET_SR))
        totals["tp"] += tp
        totals["fp"] += fp
        totals["fn"] += fn
        totals["duration_s"] += duration_s
        rows.append({"tag": item.get("tag"), "tp": tp, "fp": fp, "fn": fn,
                     "events": payload["events"]})
    minutes = totals["duration_s"] / 60.0
    totals["false_alarms_per_min"] = round(totals["fp"] / minutes, 3) if minutes else 0.0
    totals["miss_rate"] = round(totals["fn"] / float(totals["tp"] + totals["fn"]), 3) \
        if (totals["tp"] + totals["fn"]) else 0.0
    return totals, rows
