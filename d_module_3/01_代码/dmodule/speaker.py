# -*- coding: utf-8 -*-
"""声纹模板、相似度匹配与候选判定（第二阶段·声纹支路）。

默认使用 MFCC 统计量的可解释后端，保证没有 CAM++ 权重时也能把流程、阈值、
状态和评测跑通；CAM++ 后端保留接口，把 3D-Speaker 的嵌入函数接进来即可替换。
"""
from __future__ import annotations

import datetime
import json
import os

import numpy as np
from scipy.fftpack import dct

from . import audio_io

STATUS_MATCHED = "matched"
STATUS_BELOW = "below_threshold"
STATUS_TOO_SHORT = "too_short"
STATUS_NO_TEMPLATES = "no_templates"
STATUS_ERROR = "error"

DEFAULT_CONFIG = {
    "model": "spectral",
    "threshold": 0.55,
    "min_voiced_ms": 1200,
    "top_k": 2,
    "max_templates": 5,
}


def _now():
    return datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def cosine(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) or 1e-12
    return float(np.dot(a, b) / denom)


class SpeakerBackend(object):
    name = "base"
    dim = 0

    def embed(self, samples, rate=audio_io.TARGET_SR):
        raise NotImplementedError


class SpectralBackend(SpeakerBackend):
    """MFCC 统计量后端：log-mel 做逐句均值方差归一，再取均值与标准差。

    这不是 CAM++，只用于没有权重时走通模板、阈值、拒识和评测；换成 CAM++
    后这里的配置与状态定义不变。
    """

    name = "spectral"
    dim = 40

    def __init__(self, n_mels=40, n_mfcc=20):
        self.n_mels = n_mels
        self.n_mfcc = n_mfcc
        self.dim = n_mfcc * 2

    def embed(self, samples, rate=audio_io.TARGET_SR):
        mel = audio_io.logmel(samples, rate, n_mels=self.n_mels)
        if len(mel) == 0:
            raise ValueError("音频过短，无法提取特征")
        # 倒谱去掉谱斜率，保留声道形状：说话人差异比内容差异更明显
        cep = dct(mel, type=2, axis=1, norm="ortho")[:, 1:self.n_mfcc + 1]
        stat = np.concatenate([cep.mean(axis=0), cep.std(axis=0)])
        norm = np.linalg.norm(stat) or 1e-12
        return (stat / norm).astype(np.float64)


class CamppBackend(SpeakerBackend):
    """CAM++（3D-Speaker）ONNX 后端，输入 80 维 Kaldi fbank，输出 192 维嵌入。

    模型来自 sherpa-onnx 发布的 3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx，
    用 tools/fetch_campp.py 下载并校验 SHA256；运行时只依赖 onnxruntime 与 numpy。
    """

    name = "campp"
    dim = 192

    def __init__(self, model_path=None):
        if not model_path:
            raise RuntimeError("CAM++ 需要模型路径：先运行 tools/fetch_campp.py")
        if not os.path.exists(model_path):
            raise RuntimeError("找不到 CAM++ 模型：%s（先运行 tools/fetch_campp.py）" % model_path)
        try:
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover - 依赖环境
            raise RuntimeError("CAM++ 需要 onnxruntime：pip install onnxruntime（%s）" % exc)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model_path, options,
                                            providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta.get("framework") != "3d-speaker" or meta.get("sample_rate") != "16000":
            raise RuntimeError("模型不是 16 kHz 的 3D-Speaker CAM++ 导出：%s" % meta)
        if meta.get("normalize_samples") != "1":
            raise RuntimeError("模型要求输入为 [-1, 1] 浮点样本")
        self.dim = int(meta.get("output_dim", 192))
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, samples, rate=audio_io.TARGET_SR):
        from .kaldi_fbank import kaldi_fbank
        if rate != audio_io.TARGET_SR:
            samples, rate = audio_io.resample(samples, rate, audio_io.TARGET_SR)
        feats = kaldi_fbank(samples)
        if feats.shape[0] < 10:
            raise ValueError("音频过短，无法提取 fbank")
        feats = feats - feats.mean(axis=0, keepdims=True)
        vector = self.session.run(None, {self.input_name: feats[None, :, :]})[0]
        vector = np.asarray(vector, dtype=np.float64).reshape(-1)
        norm = np.linalg.norm(vector) or 1e-12
        return vector / norm


class Eres2NetV2Backend(SpeakerBackend):
    """ERes2NetV2（3D-Speaker）ONNX 后端，输入同为 80 维 Kaldi fbank。

    模型来自 ModelScope 的 iic/speech_eres2netv2_sv_zh-cn_16k-common，
    ONNX 镜像为 68 MB，用 tools/fetch_eres2netv2.py 下载并校验 SHA256。
    与 CAM++ 使用同一段 Kaldi fbank 与逐句减均值，便于在完全相同的登记、
    测试录音和最小有声时长门槛下对照。
    """

    name = "eres2netv2"
    dim = 192

    def __init__(self, model_path=None):
        if not model_path:
            raise RuntimeError("ERes2NetV2 需要模型路径：先运行 tools/fetch_eres2netv2.py")
        if not os.path.exists(model_path):
            raise RuntimeError("找不到 ERes2NetV2 模型：%s（先运行 "
                               "tools/fetch_eres2netv2.py）" % model_path)
        try:
            import onnxruntime as ort
        except Exception as exc:  # pragma: no cover - 依赖环境
            raise RuntimeError("ERes2NetV2 需要 onnxruntime：pip install onnxruntime（%s）" % exc)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(model_path, options,
                                            providers=["CPUExecutionProvider"])
        meta = self.session.get_modelmeta().custom_metadata_map
        if meta.get("framework") != "3d-speaker" or meta.get("sample_rate") != "16000":
            raise RuntimeError("模型不是 16 kHz 的 3D-Speaker ERes2NetV2 导出：%s" % meta)
        if meta.get("normalize_samples") != "1":
            raise RuntimeError("模型要求输入为 [-1, 1] 浮点样本")
        self.dim = int(meta.get("output_dim", 192))
        self.input_name = self.session.get_inputs()[0].name

    def embed(self, samples, rate=audio_io.TARGET_SR):
        from .kaldi_fbank import kaldi_fbank
        if rate != audio_io.TARGET_SR:
            samples, rate = audio_io.resample(samples, rate, audio_io.TARGET_SR)
        feats = kaldi_fbank(samples)
        if feats.shape[0] < 10:
            raise ValueError("音频过短，无法提取 fbank")
        feats = feats - feats.mean(axis=0, keepdims=True)
        vector = self.session.run(None, {self.input_name: feats[None, :, :]})[0]
        vector = np.asarray(vector, dtype=np.float64).reshape(-1)
        norm = np.linalg.norm(vector) or 1e-12
        return vector / norm


class SpeakerTemplateStore(object):
    """匿名档案的声纹模板，JSON 保存，本地维护。"""

    def __init__(self, path, model="spectral", dim=80):
        self.path = path
        self.model = model
        self.dim = dim
        self.profiles = {}
        if path and os.path.exists(path):
            self.load()

    def load(self):
        with open(self.path, "r", encoding="utf-8") as f:
            data = json.load(f)
        self.model = data.get("model", self.model)
        self.dim = int(data.get("dim", self.dim))
        self.profiles = data.get("profiles", {})

    def save(self):
        parent = os.path.dirname(os.path.abspath(self.path))
        if parent and not os.path.isdir(parent):
            os.makedirs(parent)
        data = {"model": self.model, "dim": self.dim, "updated_at": _now(),
                "profiles": self.profiles}
        with open(self.path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def add(self, profile_id, vector, display_name=None, max_templates=5):
        vector = np.asarray(vector, dtype=float).tolist()
        item = self.profiles.setdefault(profile_id, {"templates": []})
        item["templates"].append(vector)
        if len(item["templates"]) > max_templates:
            item["templates"] = item["templates"][-max_templates:]
        if display_name:
            item["display_name"] = display_name
        item["updated_at"] = _now()
        return item

    def profile_ids(self):
        return sorted(self.profiles.keys())

    def centroid(self, profile_id):
        item = self.profiles.get(profile_id)
        if not item or not item.get("templates"):
            return None
        vecs = np.asarray(item["templates"], dtype=float)
        mean = vecs.mean(axis=0)
        norm = np.linalg.norm(mean) or 1e-12
        return mean / norm


class SpeakerMatcher(object):
    def __init__(self, store, config=None, backend=None):
        self.store = store
        self.config = dict(DEFAULT_CONFIG)
        self.config.update(config or {})
        self.backend = backend or self._make_backend(self.config.get("model", "spectral"))
        self.store.model = self.backend.name
        self.store.dim = self.backend.dim
        self.store.model = self.backend.name
        self.store.dim = self.backend.dim

    def _make_backend(self, name):
        if name == "campp":
            return CamppBackend(self.config.get("campp_model"))
        if name == "eres2netv2":
            return Eres2NetV2Backend(self.config.get("eres2netv2_model"))
        return SpectralBackend()

    def enroll(self, profile_id, samples, rate=audio_io.TARGET_SR, display_name=None):
        vector = self.backend.embed(samples, rate)
        self.store.add(profile_id, vector, display_name,
                       int(self.config.get("max_templates", 5)))
        return vector

    def match(self, samples, rate=audio_io.TARGET_SR):
        stats = audio_io.voiced_stats(samples, rate)
        base = {
            "model": self.backend.name,
            "threshold": float(self.config["threshold"]),
            "min_voiced_ms": int(self.config["min_voiced_ms"]),
            "voiced_ms": stats["voiced_ms"],
            "total_ms": stats["total_ms"],
            "candidates": [],
        }
        if stats["voiced_ms"] < int(self.config["min_voiced_ms"]):
            base.update({"match_status": STATUS_TOO_SHORT, "profile_id": None,
                         "similarity": None,
                         "reason": "有声时长 %d ms，低于 %d ms" %
                                   (stats["voiced_ms"], self.config["min_voiced_ms"])})
            return base
        if not self.store.profiles:
            base.update({"match_status": STATUS_NO_TEMPLATES, "profile_id": None,
                         "similarity": None, "reason": "本地没有声纹模板"})
            return base
        try:
            vector = self.backend.embed(samples, rate)
        except Exception as exc:
            base.update({"match_status": STATUS_ERROR, "profile_id": None,
                         "similarity": None, "reason": str(exc)})
            return base

        scored = []
        for pid in self.store.profile_ids():
            centroid = self.store.centroid(pid)
            if centroid is None:
                continue
            scored.append({"profile_id": pid, "similarity": round(cosine(vector, centroid), 4)})
        scored.sort(key=lambda x: x["similarity"], reverse=True)
        top_k = int(self.config.get("top_k", 2))
        base["candidates"] = scored[:top_k]
        best = scored[0] if scored else None
        if best and best["similarity"] >= float(self.config["threshold"]):
            base.update({"match_status": STATUS_MATCHED,
                         "profile_id": best["profile_id"],
                         "similarity": best["similarity"],
                         "reason": "最高相似度达到阈值"})
        else:
            base.update({"match_status": STATUS_BELOW,
                         "profile_id": None,
                         "similarity": best["similarity"] if best else None,
                         "reason": "最高相似度 %.3f 低于阈值 %.2f" %
                                   ((best["similarity"] if best else 0.0),
                                    float(self.config["threshold"]))})
        return base

    def match_file(self, path):
        samples, rate = audio_io.read_wav(path)
        samples, rate = audio_io.resample(samples, rate)
        result = self.match(samples, rate)
        result["path"] = os.path.basename(path)
        return result


def compute_eer(scores, labels):
    """等错误率：scores 越大越像同一人，labels 为 1 表示同人。"""
    scores = np.asarray(scores, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if len(set(labels.tolist())) < 2:
        return None, None
    thresholds = np.unique(np.concatenate([[-1.0], scores, [1.0]]))[::-1]
    best = None
    for th in thresholds:
        pred = scores >= th
        far = float(np.mean(pred[labels == 0])) if np.any(labels == 0) else 0.0
        frr = float(np.mean(~pred[labels == 1])) if np.any(labels == 1) else 0.0
        gap = abs(far - frr)
        if best is None or gap < best[0]:
            best = (gap, float(th), far, frr)
    _, th, far, frr = best
    return round((far + frr) / 2.0, 4), round(th, 4)


def evaluate_candidates(items, matcher):
    """按项目口径统计候选结果。

    items: [{"true_profile": "p001" 或 None, "samples": array, "rate": int, "tag": ...}]
    """
    rows = []
    counts = {"correct": 0, "wrong_person": 0, "false_accept": 0,
              "rejected": 0, "too_short": 0, "no_templates": 0, "error": 0}
    for item in items:
        result = matcher.match(item["samples"], item.get("rate", audio_io.TARGET_SR))
        truth = item.get("true_profile")
        status = result["match_status"]
        if status == STATUS_TOO_SHORT:
            counts["too_short"] += 1
        elif status == STATUS_NO_TEMPLATES:
            counts["no_templates"] += 1
        elif status == STATUS_ERROR:
            counts["error"] += 1
        elif truth is None:
            if status == STATUS_MATCHED:
                counts["false_accept"] += 1
            else:
                counts["rejected"] += 1
        elif status == STATUS_MATCHED:
            if result["profile_id"] == truth:
                counts["correct"] += 1
            else:
                counts["wrong_person"] += 1
        else:
            counts["rejected"] += 1
        rows.append({"tag": item.get("tag"), "truth": truth,
                     "predicted": result["profile_id"], "status": status,
                     "similarity": result["similarity"],
                     "voiced_ms": result["voiced_ms"]})
    total = len(items) or 1
    counts["total"] = len(items)
    counts["correct_rate"] = round(counts["correct"] / float(total), 4)
    return counts, rows
