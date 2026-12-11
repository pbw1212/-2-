# A 模块第三阶段交接

2026 年 12 月 11 日。演示采用原 X-ASR Zipformer INT8、单路输入、2 个识别线程、640 ms 解码补帧和按题型判停。热词保持关闭。树莓派 29 轮合成回放中，两种模型均命中 37/38 个字段。轻量模型将判停到出字的 P50 从 609 ms 降至 203 ms，合成录音 CER 从 2.07% 升至 3.79%。同批 4 段实麦采集的合成唤醒词中，原版命中 1 段，轻量版命中 0 段。 [板端实测汇总](树莓派实测_20261209/summary.json) · [逐轮回放](树莓派实测_20261209/replay-1t.json) · [设备信息](树莓派实测_20261209/replay-board.txt)

## 热词小样本复测

Windows 上固定原 X-ASR，回放仓库留出的 20 条合成门诊话术，其中 12 条含目标字段，8 条为普通句或近音词对照。同一批音频分别原样回放和加入 −5 dB 白噪声。热词权重固定为 1.5，通用组对每轮提供完整词表，按题型组按当前上下文选词。CER 按 211 个参考字符汇总。 [逐条输出和配置](轻量复测.json)

| 配置 | 清晰 CER | 清晰字段命中 | 带噪 CER | 带噪字段命中 | 对照句误出词表项（清晰 / 带噪） |
| --- | ---: | ---: | ---: | ---: | ---: |
| 关闭热词 | 2.37% | 25/25 | 27.01% | 13/25 | 1/8 · 0/8 |
| 通用热词 | 2.37% | 25/25 | 27.96% | 13/25 | 1/8 · 0/8 |
| 按题型选词 | 2.37% | 25/25 | 27.01% | 13/25 | 1/8 · 0/8 |

两种热词配置均未提高字段命中，通用热词在带噪条件下多 2 次字符编辑。清晰近音句「夏州路口要在哪儿下车」在三种配置下均把「夏州」写成「下周」，关闭热词时也出现该错误。

## 老年语音补充统计

对既有 285 条 SeniorTalk 真人语音的 Windows 同批输出按录音长度重算。原版和轻量版总体 CER 为 24.60% 和 24.96%。78 条不超过 1 秒的录音中，CER 分别为 60.63% 和 42.50%，空转写分别为 39 条和 12 条。其余 207 条的 CER 分别为 22.38% 和 23.88%。时长分组反映短录音表现，目标口音和轻声仍需相应标注。 [历史逐条结果](https://github.com/pbw1212/-2-/blob/9bf7e0680256c8c84177d2b30bf523cd55d04b12/a_module/%E9%AA%8C%E8%AF%81/pi_low_latency_replay.json)

## 演示与验收

现有板端记录包含 ReSpeaker 收音、三轮真实播报和摘要授权。最新全组版本 `159c30c` 在桌面通过 50 项 A、C 和集成测试。最终版本的断网冷启动及实麦验收待上板，12 月 11 日 SSH 未连通。 [历史板端声学记录](../../e_module/outputs/physical_e2e_latency_aarch64.json) · [第三阶段总装说明](https://github.com/pbw1212/-2-/blob/159c30c9d8b780559af0df8d6a834533f79b54c2/c_module/README.md#L35)

在全组最终版本和本地模型就绪后，用下面的命令启动断网演示。示例声卡填写实机设备名。A 段录制唤醒、开放轮停顿后继续说、带术语的转写和下一轮确认短答。日志核对播报完成后才开麦、长停顿后半句保留、各轮仅有一条 `ASR_FINAL`。

```bash
python -B -m integration.stage2 --phase3 --asr-threads 2 \
  --work-dir integration/runtime/phase3 --tts matcha_vocos --require-audio \
  --playback-device pulse --log phase3-board.jsonl mic --device pulse --rate 16000 --channels 1
```

## 复跑热词对照

从全组仓库根目录运行。两次命令都会给出关闭热词的基线，分别与按题型和通用词表对照。

```powershell
python -B a_module/evaluate_hotwords.py --weight 1.5 --output "$env:TEMP\a-hotwords-context.json"
$stageLexicon = Get-Content a_module/configs/clinic_hotwords.json -Raw -Encoding UTF8 | ConvertFrom-Json
$stageTerms = @(foreach ($group in $stageLexicon.PSObject.Properties) { $group.Value }) | Select-Object -Unique
$stageCommon = [ordered]@{}
foreach ($group in $stageLexicon.PSObject.Properties) { $stageCommon[$group.Name] = @($stageTerms) }
$stageCommon | ConvertTo-Json -Depth 4 | Set-Content "$env:TEMP\a-hotwords-lexicon.json" -Encoding UTF8
python -B a_module/evaluate_hotwords.py --weight 1.5 --hotwords "$env:TEMP\a-hotwords-lexicon.json" --output "$env:TEMP\a-hotwords-common.json"
```
