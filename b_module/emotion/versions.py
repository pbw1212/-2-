"""把权重版本带进每条结果里，便于回溯是哪一版模型算的。

读 ``results/stage2/model_versions.json``（由 tools/model_versions 生成）；文件不存在时
返回 ``None``，不阻断分析。
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Optional

from .. import paths

REGISTRY = paths.RESULTS_DIR / "stage2" / "model_versions.json"


def _normalize(model_id: str) -> str:
    """``iic/SenseVoiceSmall`` → ``SenseVoiceSmall``。"""
    return model_id.rstrip("/").split("/")[-1]


@lru_cache(maxsize=4)
def _load(path: str) -> dict:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def version_of(model_id: str, registry: Optional[Path] = None) -> Optional[str]:
    """返回形如 ``iic/SenseVoiceSmall@1a2b3c4d5e6f`` 的版本号。

    兼容三种写法：ModelScope ID（``iic/SenseVoiceSmall``）、路径（含
    ``iic--SenseVoiceSmall/snapshots/master`` 之类的目录）、或单纯模型名。
    """
    data = _load(str(registry or REGISTRY))
    text = str(model_id)
    tail = _normalize(text)
    for known, info in (data.get("models") or {}).items():
        if not info.get("available"):
            continue
        short = _normalize(known)
        if tail == short or short in text:
            return info.get("version")
    return None
