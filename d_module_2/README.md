# D 模块最终提交：声纹识别与声音事件检测

D 模块这一轮的两个主题是**声纹识别**和**声音事件检测**，挂在原来的多轮对话登记上，
可以独立回放和评测。

## 目录

| 目录 | 内容 |
| --- | --- |
| `01_代码/` | 可运行的 D 模块：音频工具、声纹、声音事件、对话登记，以及样例、清单、测试 |
| `02_实验结果/` | 声纹、声音事件、对话登记三组指标与逐条结果，验收记录 |
| `03_文档/` | 接口说明、状态与字段、库说明、代码讲解 |
| `04_汇报材料/` | PPT 制作概要、1 分钟汇报稿、1000 字模块介绍 |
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
```

环境：Python 3.8+，需要 numpy、scipy；对话部分只用标准库。

## 结果速览

| 支路 | 指标 | 结果 |
| --- | --- | --- |
| 声纹 | 已登记 6 条 | 全部认对，错指 0 |
| 声纹 | 未登记 2 条 | 误接受 0，均拒识 |
| 声纹 | 过短 / 静音 | 均判 `too_short` |
| 声纹 | 配对 EER | 0.125（18 对，阈值 0.945） |
| 事件 | 24 条片段 | 咳嗽、清嗓 P/R/F1 均为 1.000 |
| 事件 | 3 条连续录音 | 6 个事件全找到，漏报 0，误报 0 |
| 对话登记 | 15 条用例 | 15/15 通过（回归） |

样例说明：声纹的已登记说话人由课程网盘一段女声做音高与频带变换构造，未登记者
用网盘里另一位真实说话人；咳嗽、清嗓为合成音频。样例只用于跑通流程与评测，
**不代表真实准确率**。

## 还差什么

- CAM++ 与 YAMNet 权重未接入（本机没有模型文件），代码里留了 `CamppBackend` 与 `YamnetScorer` 两个接入位。
- 声纹样例是模拟说话人，需要换组员实录，按人划分开发与测试。
- 树莓派每轮耗时、与 A/C/E 的真实链路未测。
- 第三阶段的模型对比（CAM++ vs ERes2NetV2）与公开集校准待补。

详细说明见 `03_文档/声纹与声音事件接口.md` 和 `02_实验结果/验收记录/第二阶段验收记录.md`。
