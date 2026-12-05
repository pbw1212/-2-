"""语流分析：分段后端与指标。

对外的两件事：

* :func:`b_module.flow.segments.detect` 把一轮音频切成有声区间；
* :func:`b_module.flow.metrics.measure` 把这些区间换算成停顿、有声时长和语速。
"""

from .metrics import FlowMetrics, count_chars, measure, pauses_between  # noqa: F401
from .segments import Segment, detect, detect_energy, detect_silero  # noqa: F401

__all__ = [
    "FlowMetrics",
    "Segment",
    "count_chars",
    "detect",
    "detect_energy",
    "detect_silero",
    "measure",
    "pauses_between",
]
