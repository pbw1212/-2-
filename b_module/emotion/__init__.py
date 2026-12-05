"""语音情感识别：四类标签 + unknown。

两个后端（SenseVoiceSmall / emotion2vec+ base）在 :mod:`b_module.emotion.backends`
里薄封装，标签映射在 :mod:`b_module.emotion.labels` 里，方便单独测。
"""

from .backends import BACKENDS, analyze  # noqa: F401
from .labels import (  # noqa: F401
    EMOTION2VEC_MAP,
    LABELS,
    SENSEVOICE_TAGS,
    EmotionResult,
    aggregate_emotion2vec,
    map_sensevoice,
    parse_tags,
)

__all__ = [
    "BACKENDS",
    "EMOTION2VEC_MAP",
    "LABELS",
    "SENSEVOICE_TAGS",
    "EmotionResult",
    "aggregate_emotion2vec",
    "analyze",
    "map_sensevoice",
    "parse_tags",
]
