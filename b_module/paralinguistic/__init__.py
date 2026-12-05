"""B 模块第二、三阶段：语流分析、语音情感识别与交互提示。

对外只做两件事：

* 读 A 的 ``TURN_AUDIO_READY``（无头 PCM 轮次音频）；
* 回 C 的 ``PARALINGUISTIC_RESULT``（停顿、语速、情感、交互提示）。

端点判停在第二阶段已由 A 接管，本包不再路由 ``TURN_STOP``。
"""

from .audio import choose_ref, load_audio, resolve_ref  # noqa: F401
from .protocol import (  # noqa: F401
    AUDIO_READY,
    RESULT,
    AudioReady,
    ParalinguisticError,
    make_result,
    parse_audio_ready,
    validate_result,
)

__all__ = [
    "AUDIO_READY",
    "RESULT",
    "AudioReady",
    "ParalinguisticError",
    "choose_ref",
    "load_audio",
    "make_result",
    "parse_audio_ready",
    "resolve_ref",
    "validate_result",
]
