# E 模块第二、三阶段板端启动与验收说明

本文档面向树莓派 64 位系统（`aarch64`）与本机离线验收，涵盖硬件核验、离线模型准备、第二阶段重试验收、第三阶段多后端与盲听对照，以及同设备只读医生端摘要页启动步骤。

---

## 1. 环境与硬件核验（树莓派端）

1. **系统架构与环境**：
   ```bash
   uname -m   # 应输出 aarch64
   python3 -m venv ~/venv_speech_e
   source ~/venv_speech_e/bin/activate
   pip install -r e_module/requirements.txt -r requirements-integration.txt
   ```
   > 若已使用现有虚拟环境，确保已安装 `torch`、`scipy`、`librosa`、`pypinyin`、`jieba`、`sherpa-onnx`。

2. **ALSA 录音与外放设备核验**：
   ```bash
   arecord -l
   aplay -l
   # 以 16kHz 单声道实录 3 秒并用默认或指定外放设备回放
   arecord -f S16_LE -r 16000 -c 1 -d 3 /tmp/pi_mic_check.wav
   aplay /tmp/pi_mic_check.wav
   # 若外接 USB 声卡在 card 1 device 0，显式指定设备：
   aplay -D plughw:1,0 /tmp/pi_mic_check.wav
   ```
   若默认输出非目标扬声器，后续运行验证或联调命令时传入 `--audio-device plughw:1,0`（按 `aplay -l` 实际卡号调整）。在树莓派 4B 板端（3.5 mm 耳机口常见为 `card 2`，即 `--audio-device plughw:2,0`）可先执行 `amixer -c 2 sset PCM 85% unmute` 确认未静音。

3. **ARM64 / `aarch64` 运行时兼容性说明**：
   - `e_module/tacotron_compat.py` 在 `CompatSTFT` 中对偶数 FFT 点数采用闭式实数 DFT 伪逆并用 `torch.linalg.pinv` 计算 Mel 逆矩阵，规避部分树莓派 OpenBLAS `np.linalg.pinv` 死锁。
   - `e_module/tts_engine.py` 在 Linux `aarch64` 下默认关闭 PyTorch `oneDNN/mkldnn` 卷积后端（可通过 `SPEECH_ENABLE_MKLDNN=1` 覆盖），避免 Tacotron2 推理卡滞。

---

## 2. 离线权重路径准备（断网运行前）

1. **Tacotron2 课程基线权重**：将课程包置于 `~/speech/语音合成/tacotron2`（或通过环境变量显式指定）：
   ```bash
   export SPEECH_TACOTRON2_DIR=~/speech/语音合成/tacotron2
   export SPEECH_TACOTRON2_CKPT=$SPEECH_TACOTRON2_DIR/logs/checkpoint_latest.pt
   ```
2. **Matcha + Vocos 与轻量 VITS-AISHELL3 权重**（存放于 `e_module/models/sherpa/`，不入 Git）：
   ```bash
   python e_module/fetch_models.py --backend all
   ```
   完成后目录包含 `matcha-icefall-zh-baker/`、`vocos-22khz-univ.onnx` 与 `vits-icefall-zh-aishell3/`。断网后直接从本地读取，不访问任何外部网络。

---

## 3. 第二阶段：板端实机播放与 T03 失败重试验收

1. **自动化 + 真实扬声器闭环验证**（依次校验短补问、T03 早到 `TURN_CONTEXT` + 注入播报失败 + 同轮新 `reply_id` 重试、`speech_hints` 改口确认、迟到旧轮与重复 `reply_id` 去重、以及摘要交接状态机）：
   ```bash
   # 先用 Tacotron2 真实出声验证（外接声卡按需加 --audio-device plughw:1,0）
   python e_module/run_phase2_verify.py --backend tacotron2 --play-real
   # 再用 Matcha + Vocos 真实出声验证
   python e_module/run_phase2_verify.py --backend matcha_vocos --play-real
   ```
   输出产物位于 `e_module/outputs/phase2_verify_<backend>_<arch>.json` 与对应 `.jsonl` 事件轨迹。

2. **整机联调命令（A+B+C+D+E）**：
   ```bash
   # 指定 TTS 后端与 ALSA 设备
   python -m integration --mode mic --identify --llm local --tts matcha_vocos --audio-device plughw:1,0
   ```

---

## 4. 第三阶段：多后端对照、分段先播与盲听评估

1. **多后端受控对比（固定线程与关闭缓存）**：
   ```bash
   python e_module/benchmark_phase3.py --threads 2
   ```
   自动生成：
   - 原始全量指标：`e_module/outputs/phase3_backend_benchmark_<arch>.json`
   - 数据集 × 方法对照矩阵：`e_module/outputs/phase3_matrix_<arch>.md`

2. **可解释盲听评估包生成与计分**：
   ```bash
   # 生成去标签、响度对齐、拉丁方轮换的盲听测试包（含网页打分表）
   python e_module/listening_eval.py --backend matcha_vocos --generate
   # 收集导出的 JSON 后按受试人群与声学条件统计字段复述率及自然度
   python e_module/listening_eval.py --score listener1.json listener2.json --key e_module/outputs/listening_pack/answer_key.json
   ```

---

## 5. 同设备只读医生端摘要页（断网本地启动）

```bash
# 仅绑定本机 127.0.0.1（带演示种子数据可加 --demo-seed，实际联调指向 runtime/handoff_summaries.sqlite3）
python -m e_module.doctor_summary_app --db integration/runtime/handoff_summaries.sqlite3 --host 127.0.0.1 --port 8765
```
打开本机浏览器访问 `http://127.0.0.1:8765/`：
- 患者未确认或未授权时显示 `尚未授权交接`，绝不展示业务字段或原始声音/声纹特征。
- 患者确认并授权对应 `revision` 后，页面自动刷新显示同版本 `summary_id`、`revision`、标准字段及来源标签与未确认项。
- 切换记录或点击 `结束查看 / 清空当前页` 立即清除当前屏幕内容。

## 6. 树莓派 4B 阶段二完整链路启动（ReSpeaker 6-Mic + 流式播报）

1. 启动 A-C-E 阶段二语音全链路（PipeWire `pulse` 采集 ReSpeaker 6-Mic，3.5mm 外放 `--playback-device plughw:2,0`；默认启用分句流式合成、纯确定性规则提取与唤醒提示音「我在，请说。」）：
```bash
~/venv_speech_e/bin/python -m integration.stage2 \
  --tts matcha_vocos \
  --threads 4 \
  --playback-device plughw:2,0 \
  --speaking-style field_protected \
  --wake-word 你好助手 \
  --wake-prompt "我在，请说。" \
  --vad-dbfs -45.0 \
  --handoff-db integration/runtime/handoff_summaries.sqlite3 \
  --share-handoff \
  mic --device pulse --rate 16000 --channels 1 --seconds 120
```
- 若需要患者在浏览器端手工二次授权，去掉 `--share-handoff` 并结合 `doctor_summary_app` 验证未授权拦截状态。

2. 可选本地 `llama-server`（已在树莓派验证服务启动与推理，仅作离线联调参考）：
```bash
LD_LIBRARY_PATH=$HOME/speech/llama-server \
  $HOME/speech/llama-server/llama-server \
  -m integration/models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 -t 4 -c 1024
```
- 板端实测提示：`qwen2.5-0.5b-instruct-q4_k_m.gguf` 在树莓派 4B CPU 上单次 `LocalFieldModel` 请求耗时约 `13.1–13.4s`（高于 `LocalFieldModel` 默认 `5.0s` 超时），且 0.5B 输出字段带 `"status": "unknown"` 会被 C 端 `validate_updates` 拦截；因此树莓派 4B 实时语音演示默认不附加 `--model-port 8080`，采用纯规则模式运行。
