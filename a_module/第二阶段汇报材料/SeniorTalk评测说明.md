# SeniorTalk 老年人句级转写评测

从南开大学与智源联合发布的 SeniorTalk `sentence_data/test` 抽取 285 条真实录音，覆盖可由该版本音频文件名解析的 19 个说话人编号，每个 15 条，共 10.81 分钟。官方测试分片合计 5,869 条。抽样在推理前固定，种子 20261203。 [官方句级数据集](https://huggingface.co/datasets/BAAI/SeniorTalk#asr-dataset)

![SeniorTalk 字符错误率和空转写](SeniorTalk转写结果.png)

| 设置 | 字符编辑数 / 参考字符 | 字符错误率 CER | 空转写 | 逐句全对 |
| --- | ---: | ---: | ---: | ---: |
| 单路 Zipformer INT8 | 677 / 2752 | 24.60% | 42 / 285 | 38 / 285 |
| 同一路麦克风轨 + GTCRN | 775 / 2752 | 28.16% | 46 / 285 | 24 / 285 |

GTCRN 在该批录音上让 CER 增加 3.56 个百分点，23 条减少错误、71 条增加错误、191 条编辑数相同。以样本内说话人分组做配对 bootstrap，差值的 95% 区间为 +2.17 至 +5.12 个百分点。单路 42 条空转写中，39 条为 1 秒以内录音。单路配置在 1 秒以内的 78 条中出现 39 条空转写，在其余 207 条中出现 3 条。 [逐条计数](SeniorTalk评测明细.json)

## 如何复现 A 的对照

- 数据修订为 `d1ddfa691c4b9f434a5e6abb5103e68e1c7280cb`。按官方三个测试 Parquet 分片编号及内部行顺序给全体行从 0 编号。对字符串「20261203:行号」计算 SHA-256，取前 8 字节作无符号大端整数，每个说话人前缀选排名最小的 15 行。逐条明细含全局行号，能从官方分片找回同一输入与人工参考。
- 两种方法使用同批 16 kHz 双声道录音，固定取从 0 起的第 0 声道，关闭热词与阵列波束形成。按原始标注切好的 WAV 完整解码。在两组间只切换流式 GTCRN。CER 为编辑距离总和除以参考字符总和，按代码的 `normalize()` 统一大小写、标点和空白。
- A 代码为 `adaaa0532cdf1c7fa37465418f9ecee8c173a8d6`，通过 `evaluate frontend` 所用的前端与转写函数完成。数据分片哈希和模型权重哈希见明细。 [评测代码](../module_a/stage2/evaluate.py) · [逐条明细与版本](SeniorTalk评测明细.json)

上述录音的采集条件为安静环境中的手机录音，报告指标限于已切好的句级转写。现场阵列、连续会话判停、误唤醒及真实噪声下的增强收益按配发设备另测。 [数据集采集说明](https://huggingface.co/datasets/BAAI/SeniorTalk#dataset-details)

## 下载同版测试集

本次用到的 5,869 条官方测试录音位于三个 Parquet 分片，合计约 864 MB。安装 `huggingface_hub` 后运行下列命令。下载文件的 SHA-256 及 285 条评测样本的具体行号见[评测明细](SeniorTalk评测明细.json)。训练集、验证集与完整对话集也可从[同一修订的完整文件列表](https://huggingface.co/datasets/BAAI/SeniorTalk/tree/d1ddfa691c4b9f434a5e6abb5103e68e1c7280cb)下载。

```bash
hf download BAAI/SeniorTalk --repo-type dataset --revision d1ddfa691c4b9f434a5e6abb5103e68e1c7280cb --include "sentence_data/test-*.parquet" --local-dir SeniorTalk
```

## 给 B 模块的真人长停顿回放

[交接目录](../B模块交接)中的 `SeniorTalk-turn-002.wav` 与 `SeniorTalk-turn-002.txt` 是同一次 A 模块回放的输入和 `ASR_FINAL.final_text`。TXT 保留识别原文，供 B 计算语速。音频为 16 kHz、单声道、16 位 PCM，共 5.425 秒。按 B 当前设置的 20 ms 帧长和 −45 dBFS 阈值测量，句中 3.600–4.540 秒是连续的 940 ms 停顿。

录音来自 Yang Chen 等人的 SeniorTalk（南开大学、北京智源人工智能研究院），对应上述修订的 `sentence_data/test-00000-of-00003.parquet` 第 314 行（从 0 开始），源文件名 `Elderly0015S0103W0080.wav`。导出时原样保留第 0 声道的全部采样和首尾静音。来源为官方已分段的真人对话，作为桌面回放轮输入。导出音频沿用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) 许可。 [原始分片](https://huggingface.co/datasets/BAAI/SeniorTalk/blob/d1ddfa691c4b9f434a5e6abb5103e68e1c7280cb/sentence_data/test-00000-of-00003.parquet) · [数据集说明](https://huggingface.co/datasets/BAAI/SeniorTalk)

从仓库根目录运行下列命令可复现转写。回放主程序在读完 WAV 后才送入模拟静音帧，交接 WAV 本身保留源片段长度。

```bash
python -m a_module.module_a.stage2 --single-channel replay "a_module/B模块交接/SeniorTalk-turn-002.wav" --question-types open --tail-ms 1800
```
