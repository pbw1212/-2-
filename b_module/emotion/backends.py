"""情感后端：SenseVoiceSmall 与 emotion2vec+ base 的薄封装。

两个模型都是"整轮一次推理"，输入 16 kHz 单声道 float32。模型对象按 (模型 ID, hub)
缓存在进程内——首次加载约 1–3 秒，之后每轮只做推理。

本模块只在真正调用时才 ``import funasr``，所以 ``import b_module.emotion`` 本身
不需要 torch/funasr，测试与未装模型的环境也能跑。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Mapping, Tuple

import numpy as np

from .. import paths
from .labels import EmotionResult, aggregate_emotion2vec, map_sensevoice

SAMPLE_RATE_HZ = 16_000
BACKENDS = ("sensevoice", "emotion2vec")

_MODELS: Dict[Tuple[str, str], Any] = {}


def resolve_model_path(value: str) -> str:
    """模型字段既可以是 ModelScope ID，也可以是本地目录。

    总装（``integration/side_channels.py``）要求本地目录；本地回放时也可能用相对仓库
    根的路径。这里把"相对仓库根且真实存在的目录"解析成绝对路径，其余原样返回。
    """
    path = Path(value)
    if not path.is_absolute():
        candidate = paths.REPO_ROOT / path
        if candidate.is_dir():
            return str(candidate)
    return value


def _resolve(config: Mapping, backend: str) -> Tuple[str, str]:
    cfg = config["emotion"]
    hub = str(cfg.get("hub", "ms"))
    key = "sensevoice_model" if backend == "sensevoice" else "emotion2vec_model"
    return resolve_model_path(str(cfg[key])), hub


def _model(model_id: str, hub: str) -> Any:
    key = (model_id, hub)
    if key not in _MODELS:
        from funasr import AutoModel

        _MODELS[key] = AutoModel(model=model_id, hub=hub, disable_update=True)
    return _MODELS[key]


def _check(samples: np.ndarray, sample_rate: int) -> np.ndarray:
    if sample_rate != SAMPLE_RATE_HZ:
        raise ValueError(f"情感模型需要 16 kHz 输入：{sample_rate}")
    wave = np.asarray(samples, dtype=np.float32)
    if wave.ndim != 1:
        raise ValueError(f"只接受单声道波形：shape={wave.shape}")
    if wave.size == 0:
        raise ValueError("空音频无法做情感识别")
    return np.clip(wave, -1.0, 1.0)


def sensevoice(samples: np.ndarray, sample_rate: int, config: Mapping) -> EmotionResult:
    wave = _check(samples, sample_rate)
    model_id, hub = _resolve(config, "sensevoice")
    result = _model(model_id, hub).generate(
        wave, language="zh", use_itn=True, fs=SAMPLE_RATE_HZ,
    )[0]
    text = str(result.get("text") or "")
    label, score = map_sensevoice(text)
    return EmotionResult(label=label, score=score, model="SenseVoiceSmall",
                         raw={"text": text})


def emotion2vec(samples: np.ndarray, sample_rate: int, config: Mapping) -> EmotionResult:
    wave = _check(samples, sample_rate)
    model_id, hub = _resolve(config, "emotion2vec")
    result = _model(model_id, hub).generate(
        wave, granularity="utterance", extract_embedding=False, fs=SAMPLE_RATE_HZ,
    )[0]
    labels = [str(item) for item in result.get("labels") or []]
    scores = [float(item) for item in result.get("scores") or []]
    label, score, totals = aggregate_emotion2vec(labels, scores)
    return EmotionResult(label=label, score=score, model="emotion2vec+base",
                         raw={"labels": labels, "scores": scores,
                              "mapped": {k: round(v, 4) for k, v in totals.items()}})


def analyze(
    samples: np.ndarray,
    sample_rate: int,
    backend: str,
    config: Mapping,
) -> EmotionResult:
    """按名字跑一次情感识别；未知后端直接报错。"""
    if backend == "sensevoice":
        return sensevoice(samples, sample_rate, config)
    if backend == "emotion2vec":
        return emotion2vec(samples, sample_rate, config)
    raise ValueError(f"未知的情感后端：{backend!r}（可选 {BACKENDS}）")
