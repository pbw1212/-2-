# D 模块代码：声纹识别、声音事件检测与对话登记

本目录是 D 模块的可运行实现，三个部分互相独立、共用音频工具：

- **声纹**：CAM++、ERes2NetV2（3D-Speaker ONNX）与 MFCC 三个后端，模板登记、余弦匹配、五种状态；
- **声音事件**：规则基线与 YAMNet 两个后端，滑窗、分类别阈值、合并、边界细化；
- **对话登记**：第一阶段的多轮登记状态机，作为底座保留，26 项测试里包含它的回归。

## 1. 环境

- Python 3.8+；对话登记只用标准库。
- 声纹/事件需要 `numpy`、`scipy`；ONNX 需要 `onnxruntime`；YAMNet 需要 `tensorflow`（tflite 解释器）。
- 完整依赖列表见 `requirements.txt`。

```bash
pip install -r requirements.txt
python tools/fetch_campp.py        # 下载 CAM++（约 28 MB，不入库）
python tools/fetch_eres2netv2.py   # 下载 ERes2NetV2（约 68 MB，不入库）
```

## 2. 快速开始

```bash
python -m unittest discover -s tests -v          # 26 项测试
python run.py demo                               # 对话登记回放
python run.py speaker-init --manifest manifests/speaker_enroll.jsonl
python run.py speaker --wav samples/speaker/test/p002_t1.wav
python run.py events  --wav samples/events/clips/cough_01.wav --config config/sound_events.json
python run.py analyze --wav samples/events/continuous/cont_01.wav --turn 3
```

`analyze` 一次输出三类结果：`PROFILE_SUGGESTION`、`ACOUSTIC_EVENT_RESULT`（联调口径）和
兼容用的 `SOUND_EVENT_CANDIDATE`。

## 3. 第三阶段复跑

```bash
# 声纹：SeniorTalk 19 位老人，42 条测试
python tools/stage3_speaker.py

# 连续录音开发/测试集（VocalSound + SeniorTalk）
python tools/build_stage3_timeline.py

# 事件：片段、阈值网格、合并策略、留出录音、背景语音叠加
python tools/stage3_events.py

# D→C 回放、桌面耗时
python tools/replay_c_consumer.py
python tools/benchmark_stage3.py --device desktop --repeat 3
```

数据准备见 `../03_文档/数据与复跑说明.md`。仓库只带构造样例，第三方音频和大型模型不随包提供。

## 4. 目录

```
01_代码/
├── run.py                  命令行入口
├── dmodule/
│   ├── audio_io.py         读音频、重采样、分帧、能量/梅尔特征
│   ├── kaldi_fbank.py      80 维 Kaldi fbank（两个声纹 ONNX 共用前端）
│   ├── speaker.py          模板、CAM++/ERes2NetV2/MFCC 后端、匹配与评测
│   ├── sound_events.py     规则、YAMNet、分类别阈值、合并与边界
│   ├── events.py           事件封装（含 ACOUSTIC_EVENT_RESULT）
│   ├── policy.py / draft.py / store.py / nlu_sim.py   对话登记底座
│   └── evaluation.py       对话用例评测
├── config/                 声纹、事件、冻结配置、词表、档案
├── models/                 YAMNet tflite + 类别表（声纹模型用 fetch 下载）
├── manifests/              真实与合成数据的 JSONL 清单
├── samples/                合成样例、SeniorTalk、VocalSound、拼接录音
├── tools/                  提取、校准、第三阶段评测、耗时、树莓派脚本
└── tests/                  26 项单元/集成测试
```

第三阶段冻结入口：

- `config/speaker_campp.json`：CAM++，阈值 0.61；
- `config/sound_events_yamnet.json`：咳嗽 0.65、清嗓 0.15；
- `config/frozen_stage3.json`：模型、阈值、数据和回退边界总览。

## 5. 第三阶段结果摘要

| 实验 | 结果 |
| --- | --- |
| SeniorTalk 声纹（42 条测试） | CAM++ 候选正确 18/21、未登记误接受 0、EER 0.0368；ERes2NetV2 17/21、0、EER 0.0480 |
| 模板策略 | CAM++ 1/2/3 段 EER 0.1328 / 0.0573 / 0.0368 |
| 事件片段（232 条） | 固定阈值咳嗽 F1 0.657；联合校准 0.709，清嗓 0.423 → 0.490 |
| 连续录音（6 条 / 119.9 秒） | 固定 F1 0.372；第三阶段 F1 0.531，漏报 0.458，误报 6.00 次/分钟 |
| D→C 回放 | 8 个分支全部通过（模拟消费端） |
| 桌面耗时 | CAM++ + YAMNet 同轮 P50 56 ms、P90 145 ms |

完整数字、失败例和限制见 `../02_实验结果/验收记录/第三阶段验收记录.md`。

## 6. 限制

- CAM++ / ERes2NetV2 权重不入库，先运行 `tools/fetch_*.py`。
- 树莓派板端、ReSpeaker 实录、真实 C 进程和组内真人实录本轮未完成；真实 C 要求 Python 3.10+。
- 清嗓查准和连续录音每分钟误报仍是短板；第三阶段联合校准偏向召回。
- 合成样例只用于工程回归，不作为准确率依据；第三方数据音频不入库。
