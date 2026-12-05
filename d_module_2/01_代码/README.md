# D 模块代码：声纹识别、声音事件检测与对话登记

本目录是 D 模块的可运行实现，三个部分互相独立、共用音频工具：

- **声纹**：CAM++（3D-Speaker ONNX）与 MFCC 两个后端，模板登记、余弦匹配、五种状态；
- **声音事件**：规则基线与 YAMNet 两个后端，滑窗、合并、边界细化；
- **对话登记**：第一阶段的多轮登记状态机，作为底座保留，24 项测试里包含它的回归。

## 1. 环境

- Python 3.8+；对话登记只用标准库。
- 声纹/事件需要 `numpy`、`scipy`；CAM++ 需要 `onnxruntime`；YAMNet 需要 `tensorflow`（tflite 解释器）。
- 画图需要 `matplotlib`。完整列表见 `requirements.txt`。

```bash
pip install -r requirements.txt
python tools/fetch_campp.py        # 下载 CAM++（约 28 MB，不入库）
```

## 2. 快速开始

```bash
python -m unittest discover -s tests -v          # 24 项测试
python run.py demo                               # 对话登记回放
python run.py speaker --wav samples/speaker/test/p002_t1.wav
python run.py events  --wav samples/events/clips/cough_01.wav
python run.py analyze --wav samples/events/continuous/cont_01.wav --turn 3
```

`analyze` 一次输出三类结果：`PROFILE_SUGGESTION`、`ACOUSTIC_EVENT_RESULT`（联调口径）和
兼容用的 `SOUND_EVENT_CANDIDATE`。

## 3. 真实数据评测

```bash
# 声纹：SeniorTalk（19 位老人）
python tools/extract_seniortalk.py --parquet <test-00000> <test-00001> <test-00002>
python tools/calibrate_speaker.py \
  --dev-enroll manifests/seniortalk_dev_enroll.jsonl \
  --dev-test manifests/seniortalk_dev_test.jsonl \
  --test-enroll manifests/seniortalk_enroll.jsonl \
  --test manifests/seniortalk_test_all.jsonl --config config/speaker_campp.json
python tools/compare_templates.py

# 事件：VocalSound（开发 80 / 测试 200）
python tools/extract_vocalsound.py
python tools/evaluate_events_real.py
python tools/confusion_events.py
python tools/evaluate_timeline_real.py

# D→C 回放、耗时
python tools/replay_c_consumer.py
python tools/benchmark_latency.py
bash tools/pi_batch.sh            # 树莓派（ARM64）批量回放
```

数据下载方法见 `../03_文档/数据与复跑说明.md`。仓库只带构造样例，第三方音频不随包提供；
换数据时重新生成 `samples/` 与 `manifests/` 即可。

## 4. 目录

```
01_代码/
├── run.py                  命令行入口
├── dmodule/
│   ├── audio_io.py         读音频、重采样、分帧、能量/梅尔特征
│   ├── kaldi_fbank.py      80 维 Kaldi fbank（CAM++ 前端）
│   ├── speaker.py          模板、CAM++/MFCC 后端、匹配与评测
│   ├── sound_events.py     能量/谐波性规则、YAMNet、合并与边界
│   ├── events.py           事件封装（含 ACOUSTIC_EVENT_RESULT）
│   ├── policy.py / draft.py / store.py / nlu_sim.py   对话登记录底座
│   └── evaluation.py       对话用例评测
├── config/                 声纹、事件、词表、档案配置
├── models/                 YAMNet tflite + 类别表（CAM++ 用 fetch 下载）
├── manifests/              真实与合成数据的 JSONL 清单
├── samples/                合成样例、SeniorTalk、VocalSound、拼接录音
├── tools/                  提取、校准、评测、画图、耗时、树莓派脚本
└── tests/                  24 项单元/集成测试
```

## 5. 结果摘要

| 实验 | 结果 |
| --- | --- |
| SeniorTalk 声纹（35 条测试） | CAM++ 正确 19、错指 0、误接受 0、EER 0.000；MFCC EER 0.104 |
| VocalSound 事件（232 条） | 规则咳嗽 F1 0.491；YAMNet 校准 0.727；清嗓 0.247 → 0.460 |
| 拼接连续录音（6 条） | 规则漏报 0.75；YAMNet 漏报 0.50 |
| D→C 回放 | 6 个分支全过（模拟消费端） |
| 桌面耗时 | 规则 P50 16 ms、YAMNet 47 ms、声纹匹配 180 ms |

详细数字与口径见 `../02_实验结果/验收记录/第二阶段验收记录.md`。

## 6. 限制

- CAM++ 权重不入库，先运行 `tools/fetch_campp.py`。
- 树莓派实测、ReSpeaker 实录、真实 C 进程联调尚未完成。
- 清嗓查准偏低（0.36），连续录音漏报仍高，1.2 秒有声门槛对老年短句偏严。
- 合成样例只用于工程回归，不作为准确率依据。
