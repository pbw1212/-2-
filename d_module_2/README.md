# D 模块最终提交：声纹识别与声音事件检测

D 模块这一轮的两个主题是**声纹识别**和**声音事件检测**，挂在原来的多轮对话登记上，
可以独立回放和评测。

## 目录

| 目录 | 内容 |
| --- | --- |
| `01_代码/` | 可运行的 D 模块：音频工具、声纹、声音事件、对话登记，构造样例、清单、测试 |
| `02_实验结果/` | 声纹、声音事件、对话登记三组指标与逐条结果，验收记录 |
| `03_文档/` | 接口说明、数据与复跑、状态与字段、库说明、代码讲解 |
| `04_汇报材料/` | 正式 PPTX（4 页）、1/3 分钟稿、1000 字介绍、答辩问答、结果汇总、图 1–8 |
| `05_演示/` | 第一阶段对话登记的演示视频与脚本（底座） |

## 快速开始

```bash
cd 01_代码
python -m unittest discover -s tests -v          # 24 项测试
python run.py speaker --wav samples/speaker/test/p002_t1.wav
python run.py events --wav samples/events/clips/cough_01.wav
python run.py analyze --wav samples/events/continuous/cont_01.wav --turn 3
python run.py speaker-eval --manifest manifests/speaker_test.jsonl \
    --enroll manifests/speaker_enroll.jsonl --out "../02_实验结果/声纹"
python run.py events-eval --clips manifests/events_clips.jsonl \
    --timeline manifests/events_timeline.jsonl --out "../02_实验结果/声音事件"
python run.py events-eval --clips manifests/events_clips.jsonl \
    --timeline manifests/events_timeline.jsonl --config config/sound_events_yamnet.json \
    --out "../02_实验结果/声音事件/yamnet"
python tools/yamnet_scores.py          # 逐条 YAMNet 分数
```

环境：Python 3.8+，需要 numpy、scipy；CAM++ 另需 `onnxruntime`（`pip install onnxruntime`），
其余只依赖标准库。

## 结果速览

| 支路 | 指标 | 结果 |
| --- | --- | --- |
| 声纹（CAM++，SeniorTalk 19 人） | 35 条测试 | 正确 19、错指 0、误接受 0、拒识 2、过短 6；EER 0.000 |
| 声纹（MFCC，同一批） | 35 条 | 正确 17、误接受 4、EER 0.104 |
| 事件（YAMNet 校准，VocalSound） | 232 条 | 咳嗽 F1 0.727、清嗓 F1 0.460、四类准确率 0.772 |
| 事件（规则基线，同一批） | 232 条 | 咳嗽 F1 0.491、清嗓 F1 0.247 |
| 连续录音（6 条拼接） | 79 秒 | 规则漏报 0.75；YAMNet 漏报 0.50 |
| D → C 回放 | 6 个分支 | 6/6 通过（模拟消费端） |
| 对话登记 | 15 条用例 | 15/15 通过（回归） |

样例说明：仓库**不包含第三方数据音频**。`samples/speaker` 与 `samples/events` 是构造
样例，只用于工程回归和演示；真实实验用的 SeniorTalk、VocalSound 需按
`03_文档/数据与复跑说明.md` 下载生成，结果文件仍保留在 `02_实验结果/`。

## 还差什么

- CAM++ 与 YAMNet 都已用真实公开数据跑通：SeniorTalk 上 CAM++ EER 0、MFCC 0.104；VocalSound 上 YAMNet 校准后咳嗽 F1 0.727（规则 0.491），清嗓仍偏弱（0.460）。
- YAMNet 已接入真实 tflite 并跑通，但合成事件得分为 0，必须换真实咳嗽、清嗓录音才能评测。
- 声纹样例是模拟说话人，需要换组员实录，按人划分开发与测试。
- 树莓派每轮耗时：脚本已提供（`tools/pi_batch.sh`），桌面端 P50 已测，板端未跑。
- 真实 C 进程：仓库 C 模块要求 Python 3.10+，本机 3.8 无法导入；用模拟消费端回放 6/6，字段已对齐。
- ReSpeaker 实录未做。
- 第三阶段的模型对比（CAM++ vs ERes2NetV2）与公开集校准待补。

详细说明见 `03_文档/声纹与声音事件接口.md` 和 `02_实验结果/验收记录/第二阶段验收记录.md`。
