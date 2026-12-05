"""记录模型与数据集的版本（第二阶段验收要求“记录模型版本”）。

模型目录里的 ``snapshots/master`` 是可变的名字，不能当版本用；这里对权重文件取
SHA-256 前 12 位作为版本号，同时记大小、修改时间、库版本，以及两份数据集的哈希。

    python -m b_module.tools.model_versions
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, Optional

from b_module import paths

MODELS_ROOT = paths.CACHE_DIR / "modelscope" / "models"
OUT = paths.RESULTS_DIR / "stage2" / "model_versions.json"

MODEL_WEIGHTS = {
    "iic/SenseVoiceSmall": ("iic--SenseVoiceSmall", "snapshots/master/model.pt"),
    "iic/emotion2vec_plus_base": ("iic--emotion2vec_plus_base", "snapshots/master/model.pt"),
}
DATASETS = {
    "SeniorTalk(train-0012.tar)": paths.CACHE_DIR / "datasets" / "SeniorTalk" / "dialogue_data" / "wav" / "train" / "train-0012.tar",
    "ESD(ESD.zip)": paths.CACHE_DIR / "datasets" / "ESD" / "ESD.zip",
}
LIBS = ("torch", "funasr", "modelscope", "silero-vad", "numpy")


def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def describe_file(path: Path) -> Dict[str, Any]:
    return {
        "path": str(path.relative_to(paths.REPO_ROOT)) if path.is_relative_to(paths.REPO_ROOT) else str(path),
        "size_mb": round(path.stat().st_size / 1024 ** 2, 1),
        "sha256": sha256_file(path),
    }


def library_versions() -> Dict[str, Optional[str]]:
    from importlib.metadata import PackageNotFoundError, version

    found: Dict[str, Optional[str]] = {}
    for name in LIBS:
        try:
            found[name] = version(name)
        except PackageNotFoundError:
            found[name] = None
    return found


def collect(models_root: Path = MODELS_ROOT) -> Dict[str, Any]:
    models: Dict[str, Any] = {}
    for model_id, (folder, weights) in MODEL_WEIGHTS.items():
        path = models_root / folder / weights
        if not path.is_file():
            models[model_id] = {"available": False}
            continue
        info = describe_file(path)
        info["available"] = True
        info["version"] = f"{model_id}@{info['sha256'][:12]}"
        models[model_id] = info

    datasets: Dict[str, Any] = {}
    for name, path in DATASETS.items():
        if path.is_file():
            info = describe_file(path)
            info["available"] = True
            info["version"] = info["sha256"][:12]
            datasets[name] = info
        else:
            datasets[name] = {"available": False}

    return {
        "schema_version": 1,
        "recorded_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "executable": sys.executable,
        "libraries": library_versions(),
        "models": models,
        "datasets": datasets,
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# 模型与数据版本",
        "",
        f"记录时间：{report['recorded_at']}　Python {report['python']}",
        "",
        "| 对象 | 版本 / 哈希前 12 位 | 大小 |",
        "| :--- | :--- | ---: |",
    ]
    for name, info in report["models"].items():
        if info.get("available"):
            lines.append(f"| {name} | `{info['sha256'][:12]}` | {info['size_mb']} MB |")
        else:
            lines.append(f"| {name} | 未下载 | — |")
    for name, info in report["datasets"].items():
        if info.get("available"):
            lines.append(f"| {name} | `{info['sha256'][:12]}` | {info['size_mb']} MB |")
        else:
            lines.append(f"| {name} | 未下载 | — |")
    lines += ["", "| 库 | 版本 |", "| :--- | :--- |"]
    for name, ver in report["libraries"].items():
        lines.append(f"| {name} | {ver or '未安装'} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.tools.model_versions")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--models-root", type=Path, default=MODELS_ROOT)
    args = parser.parse_args(argv)

    report = collect(args.models_root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    args.out.with_suffix(".md").write_text(render_markdown(report), encoding="utf-8")
    print(render_markdown(report))
    print(f"已写出 {args.out} 与 {args.out.with_suffix('.md')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
