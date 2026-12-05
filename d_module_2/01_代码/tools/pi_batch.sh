#!/usr/bin/env bash
# D 模块树莓派（ARM64）批量回放与耗时测量。
# 用法：把整个 01_代码 目录拷到树莓派，安装依赖后运行：
#   bash tools/pi_batch.sh
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -f models/campplus.onnx ]; then
  echo "== 下载 CAM++ 权重 =="
  python3 tools/fetch_campp.py
fi

echo "== 依赖检查 =="
python3 - <<'PY'
import sys
print("python", sys.version.split()[0])
for name in ("numpy", "scipy", "onnxruntime", "tensorflow"):
    try:
        module = __import__(name)
        print(name, getattr(module, "__version__", "ok"))
    except Exception:
        print(name, "MISSING")
PY

echo "== 批量耗时（P50/P90） =="
python3 tools/benchmark_latency.py --device pi --repeat 3 \
  --out ../02_实验结果/耗时_pi.json

echo "== 事件批量回放（YAMNet 校准阈值） =="
python3 - <<'PY'
import json, os, sys
sys.path.insert(0, ".")
from dmodule import audio_io, sound_events

scorer = sound_events.YamnetScorer("models/yamnet.tflite", 42, 43)
rows = [json.loads(line) for line in open("manifests/events_real_test.jsonl", encoding="utf-8")]
hits = 0
for row in rows[:50]:
    samples, rate = audio_io.load_16k(row["path"])
    scores = scorer.score(samples, rate)
    cough = float(scores[:, 0].max())
    throat = float(scores[:, 1].max())
    if cough >= 0.91 or throat >= 0.33:
        hits += 1
print("前 50 条中触发事件：%d 条" % hits)
PY

echo "完成，结果见 ../02_实验结果/耗时_pi.json"
