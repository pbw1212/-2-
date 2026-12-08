# A 模块语音入口

## 第二阶段配发设备与联调

[第二阶段汇报支撑材料](第二阶段汇报材料/README.md)汇总分工、回放证据、老年语音评测和板端验收。

[树莓派低延迟运行](树莓派低延迟.md)记录轻量模型的安装、整机命令和延迟复测方法。

A 接收原生多通道采样，以实际阵列几何做 GCC-PHAT 来向估计与延时求和，可接流式 GTCRN。Zipformer 消费 16 kHz、单声道、16 位小端 PCM，按 20 ms 分包。A 使用旧 B 的判停策略控制本轮收尾。C 接收 ASR_FINAL，B 和 D 接收同一轮少处理音频与可选的增强轨。

### 安装和回放

从全组仓库根目录执行。使用 Python 3.11 或 3.12 的虚拟环境。树莓派录音需要系统 PortAudio 支持，例如 Raspberry Pi OS 的 libportaudio2。

```text
python -m pip install -r a_module/requirements-stage2.txt
python a_module/fetch_models.py --stage2
python -m a_module.module_a.stage2 --help
python -m a_module.module_a.stage2 --trace-ticks replay a_module/examples/clinic/audio/test_02-01.wav --tail-ms 2000
```

回放中的 C 和 E 控制事件在日志中标为 simulated_C_E。用两份格式相同的录音可复现连续轮。传入 --wake-wav 时，也用同格式录音验证唤醒再开始业务轮。--tail-ms 生成等长静音用于端点回放，JSONL 会记录补帧设置。

### 采集和阵列

配发设备先用 arecord -l 和 devices 查声卡，再录原始 WAV，检查逐路峰值、RMS、削波以及采样连续性。--rate、--channels 指设备采集格式。--reference-channel 为实测可用的基准麦克风，声道从 0 开始。阵列仅选实际麦克风声道。用已知站位核验通道顺序和正前方零点。

```bash
python -m a_module.module_a.stage2 devices
python -m a_module.module_a.stage2 --device "$CAPTURE_DEVICE" --rate "$CAPTURE_RATE" --channels "$CAPTURE_CHANNELS" capture received-array.wav --seconds 8
python -m a_module.module_a.stage2 --device "$CAPTURE_DEVICE" --rate "$CAPTURE_RATE" --channels "$CAPTURE_CHANNELS" --reference-channel "$REFERENCE_CHANNEL" --single-channel mic --turns 2 --question-types open yes_no
```

--array 接收含 channels 和 positions_m 的 JSON，坐标单位为米，行序与通道一一对应。+x 是正前方 0°，+y 是 90°。以下仅说明文件结构，实验时填配发设备的实测通道与坐标。

```json
{"channels":[0,1,2],"positions_m":[[0.04,0.0],[0.0,0.04],[-0.04,0.0]]}
```

用 --locate 开定位，用 --beamform 开波束形成。固定站位对照可用 --fixed-angle 直接指定波束角度。--single-channel 使用选定基准麦克风，旁路阵列和 GTCRN。单路和开关组合均可使用同一份原始录音回放。

### GTCRN、KWS 和判停配置

联网用 --stage2 准备 A 的 Zipformer，用 --stage2-frontend 同时准备可选的 GTCRN 和独立中文 KWS。下载器校验各项权重，并将前端模型放到 a_module/models/stage2。

```text
python a_module/fetch_models.py --stage2-frontend
python -m a_module.module_a.stage2 --gtcrn a_module/models/stage2/gtcrn_simple.onnx replay a_module/examples/clinic/audio/test_02-01.wav --tail-ms 2000
python -m a_module.module_a.stage2 --kws a_module/models/stage2/kws --keywords a_module/configs/stage2_wake_keywords.txt mic
```

默认待机用流式转写匹配「你好助手」。配置 --kws 和 --keywords 后使用独立关键词模型。台架试验可替换同词的音素表、触发阈值和增强组合。GTCRN 使用带 sherpa-onnx 元数据的流式 ONNX。模型来源见 [sherpa-onnx 中文 KWS 发布](https://k2-fsa.github.io/sherpa/onnx/kws/pretrained_models/index.html#sherpa-onnx-kws-zipformer-wenetspeech-3-3m-2024-01-01) 和 [GTCRN 官方实现](https://github.com/Xiaobin-Rong/gtcrn)。

判停通过 --endpoint 选择 fixed:900、adaptive_question 或 adaptive_text。默认题型初值为 open 1500 ms、targeted 和 yes_no 600 ms、题型缺失 900 ms。--endpoint-config 可读取与 b_module/config/endpoint.json 同结构的现场配置。要试更长的开放轮，需同时核对开放轮阈值和 limits.max_wait_ms。旧 demo_pause.wav 的可观测静音约 1.9 秒，默认开放轮会提前收尾。

### 总装接入

入口为 python -m a_module.module_a.stage2 serve。加 --capture 由 A 直接读取设备，或由总装提供 PCM。进程内可直接调用 [Stage2A](module_a/stage2/runtime.py)。事件循环串行派发控制和采样。

1. A 返回本地 wake 通知和新 session_id。总装将其交给 C 建立会话，用户轮从 1 开始。
2. 把 C 的 TURN_CONTEXT 与 E 的 LISTEN_START 作为两条协议 v1 JSONL 送给 A。A 校验同会话同轮和 mic_buffer_flushed=true。总装在播放完成回执经 C 消费后发出 LISTEN_START。
3. 管道模式的待机 PCM 行使用 op=pcm、data 为 20 ms 以内原生 PCM16 的 Base64。业务帧另带 session_id 和 turn_id。A 判停后只产生一次 ASR_FINAL 并结束该轮，后续旧帧丢弃。调试用 TURN_STOP 和可选 ASR_TICK 由总装写入 trace。
4. TURN_AUDIO_READY 的 audio_ref 为本机无头 PCM 文件，格式 16 kHz、单声道、pcm_s16le。enhanced_audio_ref 有值时使用同样格式和样本数。B、D 读完分别发带会话、轮次和 consumer 的 op=release_audio。两方确认后或默认 60 秒超时后清理。--log 保留事件和音频范围，省略音频引用。
5. 终止回复播完后，给 A 发带 session_id 的 op=end_session。A 回到待机。播放器失败期间保留关闭状态，重试完成后按新一轮门控放行。输入溢出、设备和解码错误使用 ASR_FINAL status=error，整轮静音使用 no_input。

### 四类实录对照

以 JSON 清单中的 cases 指向原始 WAV，路径相对于清单。dataset 和 source 记录数据集与来源。每条填唯一 id、wav、可选 speaker，再按实验补标注。

| evaluate 的类别 | 样本标注 | 输出 |
| --- | --- | --- |
| direction | angle_deg | 估计来向、角度误差、角度跳变 |
| frontend | reference_text、key_phrases | 单路、延时求和及启用 GTCRN 时的可选组合。记录 CER、字段命中和前端耗时 |
| wake | wake_present，可选 wake_end_ms | 转写匹配及独立 KWS 的命中、漏唤醒、误唤醒、负样本时长和流式触发延迟 |
| endpoint | speech_end_ms，静音填 null，加 question_type | 固定、题型分档与文本微调的提前截断、未触发、P50/P90 延迟和判停到最终转写耗时 |

```text
python -m a_module.module_a.stage2 --array measured-array.json evaluate direction cases.json
python -m a_module.module_a.stage2 --array measured-array.json --gtcrn a_module/models/stage2/gtcrn_simple.onnx evaluate frontend cases.json
python -m a_module.module_a.stage2 --kws a_module/models/stage2/kws --keywords a_module/configs/stage2_wake_keywords.txt evaluate wake cases.json
python -m a_module.module_a.stage2 evaluate endpoint cases.json --tail-ms 2000
```

以上对照输出逐样本与汇总 JSON。锁定开发集阈值后用按说话人分开的复测集。实机记录板型、系统、声卡、通道、模型和配置。E 联调时保留断网冷启动、真实问答、两轮连续、长停顿、短答、失败重试和静音记录。使用音频采样位置算端点延迟，用同机单调时钟算判停到最终转写。

## 第一阶段语音输入与声纹匹配


A 负责收音、听到“你好助手”后唤醒、边听边转写，以及按需推荐模拟档案。转写使用 X-ASR Zipformer INT8，声纹匹配使用 CAM++。档案候选交给用户确认。

### 跑起来

从这个目录执行。Windows 使用 Python 3.11 或 3.12。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe fetch_models.py
.\.venv\Scripts\python.exe -m module_a stream --realtime
```

最后一条回放一段合成复诊录音，能看到 `partial` 更新和一次 `final`。首次运行 `fetch_models.py` 会从官方发布下载模型，之后可以离线运行。已有的模型会自动校验并复用。

树莓派使用 64 位 Raspberry Pi OS 和 Python 3.11 或 3.12。录音需要 `libportaudio2`，其余命令将 `.\.venv\Scripts\python.exe` 换为 `.venv/bin/python`。本阶段完成了 Windows 本机验证，树莓派性能和全组联调是下一阶段工作。

### 试麦克风、声纹和热词

先进入上面创建的 Python 环境，或者在每行用虚拟环境的 Python 路径。

```text
python -m module_a devices
python -m module_a mic --standby
python -m module_a enroll demo-01 examples/smoke/speaker1_a_cn_16k.wav
python -m module_a identify examples/smoke/speaker1_b_cn_16k.wav
python -m module_a --decoder hotwords --context registration stream
```

`devices` 列出录音设备，`mic --standby` 可以试说“你好助手”。声纹示例先录入模拟档案，再用同一人的另一段公开样例确认能找到候选。热词默认关闭，命令中的 `registration` 同时加载科室和日期词表。

### 跟其他模块对接

用 `python -m module_a serve --enable-speaker` 启动本机演示服务。它逐行读写 UTF-8 JSON。带热词联调时，在 `serve` 前加 `--decoder hotwords`。

```json
{"op":"start","turn_id":"visit-1","context":"date"}
{"op":"pcm","turn_id":"visit-1","data":"<音频帧的 Base64 字符串>"}
{"op":"finish","turn_id":"visit-1"}
```

每轮用新的 `turn_id`。音频建议每 20 ms 发 640 字节，格式为 16 kHz、单声道、16 位小端 PCM。A 按帧输出 `audio`，文字有变化时输出 `partial`。收到 `finish` 后发一次 `final`。需要推荐档案时，在 `start` 里加 `"identify":true`，结束后还会收到 `speaker`。`cancel` 可取消本轮。

组内联调由协调器按协议 v1 转接。把 `audio` 和最近的 `partial` 整理为 `ASR_TICK` 交给 B，收到 B 的 `TURN_STOP` 就向 A 发 `finish`。把 `final` 转成 `ASR_FINAL` 给 C，将声纹候选转成 `PROFILE_SUGGESTION` 给 D。新一轮根据 D 的 `TURN_CONTEXT` 选 `department`、`date`、`registration` 或 `general` 词表，并等 E 的 `LISTEN_START` 再开启收音。

### 代码和验证从哪看

| 入口 | 负责什么 |
| --- | --- |
| `module_a/audio.py` | 收音、格式转换和 20 ms 分帧 |
| `module_a/asr.py` | 加载 Zipformer，流式更新转写 |
| `module_a/session.py` | 管理一轮的开始、唤醒、结束和输出 |
| `module_a/speaker.py` | 提取声纹，与本地 SQLite 模拟档案比较 |
| `module_a/__main__.py` | 命令行演示和逐行 JSON 接口 |
| [热词表](configs/clinic_hotwords.json) | 按问题类型设置科室、日期等候选词 |

`python verify_local.py` 检查轮次、唤醒、短答和声纹。加 `--check-mic` 额外检查麦克风。`python evaluate_hotwords.py` 复跑开关热词对照。

在同一批 20 条清晰合成录音中，WeNet 加热词识别对 21/25 个目标字段，字符错误率 12.80%。Zipformer 开关热词均为 25/25 和 2.37%。加入 −5 dB 白噪声后，两种配置均为 13/25。实验明细见[热词对照记录](验证/热词对照.json)，转写测试用的录音与参考文本见[样例清单](examples/clinic/cases.json)。

### 模型和录音来源

- X-ASR 使用 160 ms 中英流式无标点 INT8 版本。[sherpa-onnx 模型发布说明](https://k2-fsa.github.io/sherpa/onnx/x-asr/index.html)
- CAM++ 和三段声纹样例来自 3D-Speaker。[模型及公开样例](https://www.modelscope.cn/models/iic/speech_campplus_sv_zh-cn_16k-common) · [ONNX 权重](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models)
- 复诊、唤醒和短答录音使用 Windows 语音合成。随模块提供 [Apache 2.0 许可证](licenses/Apache-2.0.txt)。
