#!/usr/bin/env bash
# D 模块第三阶段树莓派（64 位）复测脚本。
# 需先把 01_代码、SeniorTalk/VocalSound 提取出的 samples 与本脚本一起放到板上。
set -euo pipefail
cd "$(dirname "$0")/.."

for model in campplus.onnx eres2netv2.onnx; do
  if [ ! -f "models/$model" ]; then
    if [ "$model" = "campplus.onnx" ]; then
      python3 tools/fetch_campp.py
    else
      python3 tools/fetch_eres2netv2.py
    fi
  fi
done

echo "== 依赖 =="
python3 - <<'PY'
import sys
print("python", sys.version.split()[0])
for name in ("numpy", "scipy", "onnxruntime", "tensorflow"):
    try:
        module = __import__(name)
        print(name, getattr(module, "__version__", "ok"))
    except Exception as exc:
        print(name, "MISSING", exc)
PY

echo "== 声纹模型对照 =="
python3 tools/stage3_speaker.py

echo "== 事件阈值、合并与时间轴 =="
python3 tools/stage3_events.py

echo "== 整轮耗时 P50/P90 =="
python3 tools/benchmark_stage3.py --device pi --repeat 3 \
  --out ../02_实验结果/第三阶段/耗时_pi.json

echo "完成；把 02_实验结果/第三阶段 回传归档。"
