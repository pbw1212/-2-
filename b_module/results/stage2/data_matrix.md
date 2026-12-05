# 数据矩阵（数据集 × 方法）

> 已跑单元格带样本数与结果路径；未跑的标「待跑」并注明等什么。

| 方法 | 第一阶段合成回放 | 组内 ReSpeaker 实录 | SeniorTalk | ESD 中文子集 |
| :--- | :--- | :--- | :--- | :--- |
| **能量阈值 + 停顿规则** | 参考停顿 6 个，检出 6 个，召回 100%<br>结果：`results/stage2/flow_compare.md` | 待跑（等 ReSpeaker 现场录音） | 参考停顿 27 个，检出 101 个，召回 100%<br>结果：`results/stage2/real_flow_compare.md`<br>偏移：起点 -320 ms、终点 +338 ms（energy-45）<br>结果：`results/stage2/flow_offset.md` | 不适用 |
| **Silero VAD + 停顿规则** | 参考停顿 6 个，检出 6 个，召回 100%<br>结果：`results/stage2/flow_compare.md` | 待跑（等 ReSpeaker 现场录音） | 参考停顿 27 个，检出 63 个，召回 100%<br>结果：`results/stage2/real_flow_compare.md` | 不适用 |
| **情感模型（SenseVoice / emotion2vec+）** | 不适用（合成音情感单调） | 待跑（等有情感标注的实录） | 不适用（数据集无情感标签） | 500 条测试；宏 F1：emotion2vec 0.924，SenseVoice 0.564<br>结果：`results/stage2/emotion_compare.json` |
| **三种问法策略** | 29 条回放；应拆 4，拆对 4，多拆 0<br>结果：`results/stage2/c_sim_compare.json` | 待跑（等现场录音） | 可选（未做） | 不适用 |

**读法**：

- “检出”多于“参考”属正常：参考只标句子之间的停顿，句内的自然停顿也会被检出；
- 停顿参考取数据集转写的句子起止时间，不是人耳听辨；
- 情感 unknown 按错处理；拆问的“应拆”按设计停顿是否达到 800 ms 判定。
