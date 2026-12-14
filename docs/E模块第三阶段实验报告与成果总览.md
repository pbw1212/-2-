# E 模块第三阶段实验报告与成果总览

> **课题定位**：面向老年医疗交互的轻量化语音合成、自适应清晰语与可靠多模态交互系统（本地 Apple Silicon `Darwin arm64` 环境全量实测版，实验线程配置 `threads=2`）。

---

## 一、三阶段技术递进与第三阶段四项独立增量

| 阶段 | 核心定位 | 代表技术与已交付内容 |
| :--- | :--- | :--- |
| **第一阶段** | 基础算法与自主改进 | Tacotron2 LSTM 动态 INT8 量化、实体边界约束 Viterbi 停顿、Attention 局部慢读与高频补偿。 |
| **第二阶段** | 模型演进与端侧闭环 | Tacotron2 / Matcha / VITS 选型、合成前 `speech_hints` 规划、等时长清晰语消融、树莓派端到端闭环（4.28 s）与只读医生端页面。 |
| **第三阶段** | **深度压缩、自适应算法、可靠性保障与多模态终端** | **01** Matcha/Vocos 7 种量化方案拆解、ODE 步数与 6 架构 10 模型 Pareto 前沿；<br>**02** 环境/用户/语义三源自适应控制器、6 种声学增强对照、5×5 噪声矩阵与 6 大语料泛化；<br>**03** TTS-ASR 三级选择性质量自检与局部重合成闭环（3A 注入 + 3B 真实审计分离）；<br>**04** 患者/医生/监控/工作台四端合一终端及 5 项整机系统并发与压力评测。 |

---

## 二、方向 01：端侧语音模型压缩、量化策略与多架构 Pareto 优化

### 2.1 Matcha 声学模型与 Vocos 声码器独立量化（`N=30` 医疗确认句，与 `N=24` 校准集严格不重合）

实现模块：[onnx_quantizer.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/onnx_quantizer.py)、[tts_backends.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/tts_backends.py)；实验脚本：[exp_phase3_quantization.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/exp_phase3_quantization.py)；原始数据：[exp1_quantization_and_models.md](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/exp1_quantization_and_models.md)。

| Matcha 声学方案 (Vocos FP32) | 声学体积 (MB) | 压缩比 | ORT / Sherpa | 峰值 RSS (MB) | RTF P50 | 声学 / 声码器耗时占比 | 双 ASR CER | 双 ASR KER | MCD / LSD (dB) |
| :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | :---: |
| `fp32` | 72.121 | 1.000× | ✓ / ✓ | 491.97 | 0.06 | 62.2% / 37.7% | 0.0477 | 0.1456 | 16.131 / 5.122 |
| `fp16` | 37.279 | 1.935× | ✗ / ✗ | — | — | — | — | — | `/encoder/Mul` FP16/FP32 类型冲突 |
| `dynamic_int8_pertensor` | 36.723 | 1.964× | ✓ / ✓ | 444.91 | 0.06 | 60.3% / 39.6% | 0.0526 | 0.1922 | 16.743 / 6.272 |
| `dynamic_int8_perchannel` | 68.431 | 1.054× | ✓ / ✓ | 469.77 | 0.06 | 60.7% / 39.2% | 0.0527 | 0.1822 | 16.166 / 5.152 |
| `static_int8` | 22.626 | 3.188× | ✓ / ✓ | 471.25 | 0.05 | 51.0% / 48.9% | 0.0536 | 0.1869 | 16.746 / 6.800 |
| `weight_only_int4` | 74.471 | 0.968× | ✓ / ✓ | 462.16 | 0.06 | 62.6% / 37.4% | 0.0482 | 0.1703 | 16.321 / 5.207 |
| **`mixed_precision_int8`** | **39.602** | **1.821×** | **✓ / ✓** | 533.73 | **0.05** | 56.0% / 43.9% | **0.0513** | **0.1642** | 16.395 / 5.700 |

Vocos 独立量化与联合优化实测表明：

- **Vocos `dynamic_int8_perchannel`**：体积压缩至 `14.01 MB`（`3.67×`），Vocos + iSTFT 平均耗时由 `246.68 ms` 降至 `101.86 ms`（**降幅 58.7%**），`dual_cer=0.0481`。
- **Vocos `weight_only_int4`（`MatMulNBits`）**：体积压缩至 `9.20 MB`（`5.59×`），`dual_cer=0.0477` 保持无损，但 Vocos + iSTFT 耗时升至 `262.36 ms`（反慢于 FP32 `246.68 ms`），定量验证了 CPU 端侧解包开销导致“低比特不必然更快”。
- **Vocos `fp16`**：因 `SimplifiedLayerNormFusion` / `InsertedPrecisionFreeCast` 节点查找失败无法初始化 ORT 会话（`25.715 MB`, `ort_runnable=False`）。
- **联合最优配置（`matcha_mixed_precision_int8 + vocos_dynamic_int8_perchannel`）**：双模型总体积由 `123.509 MB` 压缩至 **`53.607 MB`（压缩 56.6%）**，`rtf_p50` 降至 **`0.04`**（较 FP32 `0.06` 提速 33.3%），声码器+iSTFT 耗时 `102.07 ms`，`dual_cer=0.0541`。

![方向 01 量化效率与流匹配步数对比](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/p3_fig1_quantization_comparison.png)

### 2.2 流匹配 ODE 采样步数与声码器替换（`exp1b`）

- **ODE 步数（2/3/4/6/8）**：Matcha 声学平均耗时随步数线性增长：`steps=2` 为 `282.16 ms`（`mixed_precision_int8` 进一步降至 `215.72 ms`、`rtf_p50=0.04`），`steps=3` 为 `410.13 ms`（`rtf=0.06`），`steps=8` 达 `1051.03 ms`（`rtf=0.12`）。`steps=2` 与 `steps=3` 在双 ASR 代理下保持最低错误率（`CER=0.0475` / `0.0477`，`KER=0.1492` / `0.1456`）；因 Matcha 流匹配初始化高斯噪声在单句对比间具有随机性，跨步数与 `steps=8` 参考音频间的 MCD 约为 `15.6–18.1 dB`。
- **声码器横向替换**：在固定 `matcha_steps3` 下，`vocos_22khz`（`247.26 ms`, `CER=0.0477`）及其 `dynamic_int8_perchannel` 版本（`102.82 ms`, `CER=0.0481`）全面优于 `hifigan_v1`（`5494.55 ms`）、`hifigan_v2`（`494.31 ms`, `CER=0.0561`）与 `hifigan_v3`（`540.69 ms`, `CER=0.0573`）。

### 2.3 多架构 10 模型矩阵与 Pareto 最优前沿（`exp1c`）

> 兼容边界实测披露：官方 `vits-piper-zh_CN-xiao_ya-medium-fp16` 在 `sherpa-onnx` 下因 `/enc_p/Cast_1` 类型不匹配失败；`vits-piper-zh_CN-huayan-medium` 因缺少 `lexicon.txt` 在 `sherpa-onnx 2.0.3` 音素映射失败；官方 `vits-melo-tts-zh_en` 压缩包中 `model.int8.onnx` 原为 133 字节 Git-LFS 指针，经从 HuggingFace 源仓补齐真实 `51.04 MB` 权重并固化至 `fetch_models.py` 后纳入实测。

| 模型标识 | 采样率 | 体积 (MB) | 峰值 RSS (MB) | 医疗 RTF P50 | 医疗 CER | 医疗字段召回 | 通用中文 CER | Pareto |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `tacotron2_int8` | 22050 Hz | 52.99 | 823.55 | 0.12 | 0.0569 | 0.8469 | 0.0645 | ★ |
| `matcha_steps3_fp32` | 22050 Hz | 123.51 | 502.36 | 0.04 | 0.0632 | 0.8289 | 0.0594 | ★ |
| `matcha_steps3_mixed_precision_int8` | 22050 Hz | 53.61 | 487.66 | 0.04 | 0.0666 | 0.8203 | 0.0584 | — |
| `matcha_steps2_fp32` | 22050 Hz | 122.97 | 510.91 | 0.03 | 0.0644 | 0.8345 | 0.0553 | ★ |
| `vits_aishell3_8k` | 8000 Hz | 29.07 | 375.23 | 0.04 | 0.3920 | 0.2036 | 0.4414 | — |
| `piper_xiaoya_fp32` | 22050 Hz | 60.29 | 437.33 | 0.07 | 0.0643 | 0.7975 | 0.0620 | — |
| `piper_xiaoya_int8` | 22050 Hz | 17.79 | 381.53 | 0.27 | 0.0564 | 0.8436 | 0.0745 | ★ |
| `vits_fanchen_16k` | 16000 Hz | 115.65 | 524.75 | 0.48 | 0.0964 | 0.7303 | 0.0878 | — |
| `melotts_zh_fp32` | 44100 Hz | 162.53 | 611.80 | 0.58 | 0.1630 | 0.5997 | 0.1252 | — |
| `melotts_zh_int8` | 44100 Hz | 51.04 | 482.78 | 1.98 | 0.1613 | 0.5822 | 0.1428 | — |

实测结论：`vits_aishell3_8k` 的高错误率确属 8 kHz 带宽与 AISHELL-3 多说话人域外效应所致，替换为 22.05 kHz `piper_xiaoya_fp32` 后医疗 CER 即由 `0.3920` 降至 `0.0643`。此外，`piper_xiaoya_int8` 与 `melotts_zh_int8` 虽分别压缩体积 `3.39×`、`3.18×`，但 CPU 上 RTF 分别劣化 `3.86×` 与 `3.41×`。综合速度、无 PyTorch 内存（487–511 MB）与中文医疗可懂度，**Matcha（FP32 与 `mixed_precision_int8`）配合 Vocos（`dynamic_int8_perchannel`）为最优端侧主链路**。

![方向 01 多架构与量化 Pareto 前沿](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/p3_fig2_pareto_frontier.png)

---

## 三、方向 02：环境与用户感知的自适应清晰语音及跨数据集鲁棒性

实现模块：[adaptive_speech.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/adaptive_speech.py)、[dual_asr_eval.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/dual_asr_eval.py)、[phase3_datasets.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/phase3_datasets.py)；实验脚本：[exp_phase3_adaptive_speech.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/exp_phase3_adaptive_speech.py)；原始数据：[exp2_adaptive_and_robustness.md](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/exp2_adaptive_and_robustness.md)。

### 3.1 6 种声学增强方法受控对比（`N=40` 医疗确认句，统一激活段 RMS 对齐，`peak <= 0.92` 防削波）

| 增强方法 | Clean 召回 | Multi-Talker 10dB | Public Indoor 5dB | Elderly 0dB | Clean CER | 削波率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 0.8490 | 0.8429 | 0.8011 | 0.6121 | 0.0667 | 0.0 |
| `fixed_hf_eq` | 0.8490 | 0.8498 | 0.8238 | 0.6867 | 0.0666 | 0.0 |
| `multiband_eq` | **0.8546** | **0.8573** | 0.8254 | 0.6552 | 0.0682 | 0.0 |
| `noise_aware_eq` | 0.8442 | 0.8500 | **0.8342** | 0.6944 | 0.0668 | 0.0 |
| `drc` | 0.8404 | 0.8398 | **0.8342** | 0.6748 | 0.0700 | 0.0 |
| `adaptive_clear_speech` | 0.7913 | 0.7600 | 0.7625 | **0.7069** | 0.0708 | 0.0 |

![方向 02 声学增强方法对照与自适应频响及频谱图](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/p3_fig3_acoustic_enhancement_and_eq.png)

### 3.2 5×5 真实噪声 × 信噪比鲁棒性矩阵（DEMAND + MUSAN 噪声池，`Adaptive Clear Speech`）

| 环境类型 | Clean | 20 dB | 10 dB | 5 dB | 0 dB | `0 dB` 相对 Default 提升 Δ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `white_noise`（白噪声） | 0.7913 (-0.0570) | 0.7629 (-0.0819) | 0.7769 (-0.0087) | 0.7538 (**+0.0098**) | 0.6269 | **+0.0644** |
| `device_lowfreq`（设备低频） | 0.7913 (-0.0570) | 0.7546 (-0.0746) | 0.7600 (-0.0773) | 0.7935 (-0.0290) | 0.7448 | -0.0552 |
| `multi_talker`（多人交谈） | 0.7913 (-0.0570) | 0.7415 (-0.0964) | 0.7600 (-0.0854) | 0.7506 (-0.0836) | **0.7496** | **+0.0671** |
| `public_indoor`（公共室内） | 0.7913 (-0.0570) | 0.7538 (-0.0941) | 0.7494 (-0.0873) | 0.7625 (-0.0348) | 0.7436 | -0.0056 |
| `elderly_channel`（模拟老年信道） | 0.7644 (-0.0760) | 0.7850 (-0.0467) | 0.7752 (-0.0333) | 0.7508 (**+0.0104**) | **0.7069** | **+0.0917** |

**客观规律分析（ASR 代理特性与策略启用边界）**：

1. 在**强干扰与高频衰减极限场景**（如 `elderly_channel @ 0 dB`、多人交谈 `multi_talker @ 0 dB`、强白噪 `0 dB`），全链路 `adaptive_clear_speech`（语义动态切块+关键字段降速+6 频带噪声感知 EQ+音节级 DRC）发挥显著抗掩蔽增益，分别较默认播报提升 **`+9.17%`**、**`+6.71%`** 与 **`+6.44%`**（全部过程零削波 `0.0`）。
2. 在 **Clean 及中高信噪比（≥10 dB）场景**，离线 ASR 模型本身基于常规自然语速训练，慢速分块（`key_field_speed=0.75–0.78` + 多段插 pause）会改变声学帧率并略微压低机器转写的召回分数（相对 Default 约 `-3.3% ~ -9.6%`）；而单纯频谱补偿（`multiband_eq`、`noise_aware_eq`）不改变时序节奏，因此在 10 dB / 5 dB 下取得最高或并列最高 ASR 召回（`0.8573` / `0.8342`）。
3. 这在工程上直接印证了 `AdaptiveSpeechController` **分段路由** 的必要性：安静低风险场景走 `natural`（自然语速 + 轻度高频补偿），仅当处于低信噪比、患者显式要求“说慢一点”、多次重听（`repeat_count >= 2`）或病程字段更正时才切换为 `clear` / `reinforced_restate`（实测 7 类场景 `exp2d_adaptive_scenarios` 全部按规则触发且零削波）。

### 3.3 5 大语料库 + 医疗多音字困难集跨数据集泛化（全量 690 条文本、`Dual ASR`）

> 训练集关系如实标注：`biaobei` 与 Matcha Baker 训练语料同源；`aishell3` 为 VITS-AISHELL3 测试切分；`aishell1` 与 `thchs30` 为严格跨语料外部测试集；`clinic_medical` 与 `medical_polyphone_hard` 为医疗交互及多音字难点内部测试集。

- `matcha_fp32` 在跨语料外部集表现：`aishell1 (N=200)` **CER=`0.0762`**、`thchs30 (N=120)` CER=`0.1263`、`clinic_medical (N=120)` **CER=`0.0685`, 字段召回=`0.8039`, 数字准确率=`0.9392`, 否定准确率=`0.6833`, 药名准确率=`0.3667`**、`medical_polyphone_hard (N=30)` CER=`0.0835`, 召回=`0.7542`, 否定=`1.0`, 数字=`0.9318`, 药名=`0.5833`。
- `matcha_mixed_precision_int8`：`aishell1 (N=40)` **CER=`0.0689`**、`clinic_medical (N=40)` CER=`0.0562`, 召回=`0.7813`、`medical_polyphone_hard (N=30)` CER=`0.0782`, 召回=`0.7444`, 否定=`1.0`, 数字=`0.9432`。
- `piper_xiaoya_fp32`：`clinic_medical (N=40)` CER=`0.0439`, 召回=`0.7570`、`medical_polyphone_hard` 召回=`0.7333`。
- `vits_aishell3_8k`：在全部 6 个语料上 CER 达 `0.3036–0.7743`，多音字困难集字段召回仅 `0.2361`、药名 `0.0`，泛化性明显受限。

### 3.4 第 3 阶段 24 句去标签盲听评估包

已基于拉丁方轮换与统一响度对齐（`-17 dBFS` 左右等效激活 RMS 对齐）生成 24 段跨环境音频与交互网页：[listening_pack_phase3/index.html](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/listening_pack_phase3/index.html)（含 `answer_key.json`），覆盖 `clean`、`multi_talker_10dB`、`public_indoor_5dB` 与 `default / fixed_clear_speech / adaptive_clear_speech` 三种风格。**本报告严格未编造或填充任何真人听辨分数与 MOS 值，待实际组织听测后使用 `--score` 脚本回收客观汇总。**

![方向 02 噪声鲁棒性热力图与跨数据集 CER](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/p3_fig4_noise_snr_heatmap.png)

---

## 四、方向 03：面向医疗信息的语音质量自检与闭环纠错

实现模块：[quality_guard.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/quality_guard.py)、[e_service.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/e_service.py)；实验脚本：[exp_phase3_quality_guard.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/exp_phase3_quality_guard.py)；原始数据：[exp3_quality_guard.md](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/exp3_quality_guard.md)。

### 4.1 3A 受控异常注入与重合成恢复（`N=250`：正常 100 + 五类注入各 30）

| 核验策略 | 异常检出率 (TPR) | 正常误报率 (FPR) | 重合成恢复率 | 关键字段最终正确率 | 全量均延迟 / P90 (ms) | 正常流量均延迟 / P90 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_check` | 0.0000 | 0.00 | 0.0000 | 0.7340 | 0.00 / 0.00 | 0.00 / 0.00 |
| `full_check_only` | 0.9467 | 0.17 | 0.0000 | 0.7340 | 252.51 / 411.54 | 219.23 / 406.79 |
| `selective_check_only` | 0.9467 | 0.16 | 0.0000 | 0.7340 | 223.60 / 411.92 | **146.78** / 409.88 |
| **`selective_check_resynth`** | **0.9467** | **0.16** | **0.7958** | **0.8858** | 1627.88 / 3119.94 | **469.46** / 1987.55 |
| `full_check_resynth` | 0.9467 | 0.17 | 0.7958 | 0.8858 | 1660.57 / 3103.46 | 550.03 / 1899.21 |

各类别在 **`selective_check_resynth`** 下的细则：`truncation` 检出 `100%`（最终召回 `86.67%`）、`negation_omission` 检出 `100%`（最终召回 `83.89%`）、`medical_term_error` 检出 `100%`（最终召回 `86.67%`）、`numeric_misread` 检出 `93.33%`（最终召回 `87.50%`）、`signal_corruption` 检出 `80.0%`（恢复率 `91.67%`、最终召回 `89.67%`）。安全护栏验证：`GuardReport.record_mutated` 恒为 `False`，重试达上限后标记 `needs_clarification=True`，E 模块严禁自行篡改临床业务记录。

### 4.2 3B 真实未注入 TTS 合成音频独立审计（`N=150`：临床 120 + 多音字难点 30）

与人工注入集严格分离统计：

- 信号层异常：`0 / 150`；
- **双 ASR 一致判错（高置信真实 TTS 缺陷，如“大夫”“阿托伐他汀钙”“氨氯地平”读音偏误或数字混淆）**：`30 / 150`；
- **单 ASR 转写偏差（需人工听审界定归属 TTS 还是单侧 ASR 噪声）**：`8 / 150`；
- 经局部降速重合成（`override_speed=0.84` + 强化关键字段停顿）后通过双 ASR 核验解决：**`23 / 38`（60.5%）**；
- 全部 38 条标疑明细已导出至待人工复核表：[real_tts_flagged_review.csv](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/real_tts_flagged_review.csv)（初始状态均标注 `PENDING_HUMAN_REVIEW`）。

![方向 03 质量自检策略权衡与真实审计](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/p3_fig5_quality_guard_tradeoff.png)

---

## 五、方向 04：多模态适老交互终端、实时监控与整机性能

实现模块：[multimodal_app.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/multimodal_app.py)、[handoff_store.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/handoff_store.py)；实验脚本：[exp_phase3_system.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/exp_phase3_system.py)；原始数据：[exp4_system_eval.md](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/exp4_system_eval.md) 与 [live_monitor_trace.jsonl](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/live_monitor_trace.jsonl)（530 条实测事件流水）。

### 5.1 系统五项实验核心结论（4A–4E）

- **4A 纯语音 vs 语音+同步字幕与关键卡片（5 dB DEMAND/MUSAN 噪声，`N=30`）**：纯语音离线 ASR 字段确认率 `0.7339`（均重听请求 `0.767`）；同步字幕分段与卡片槽位结构实测覆盖率 `1.0000`，双通道理论有效确认率达 `0.9156`（重听请求降至 `0.133`，明确标注该项为声学实测+视觉结构完整性联合建模，非真人阅读试验）。
- **4B 固定清晰语 vs 个性化自适应（20 轮典型用户/噪声画像）**：统一使用 `dual_field_recall < 1.0` 重听阈值且固定方案在用户显式要求慢速时因未响应该诉求而计入重听。固定方案均有效任务时长 `15.612 s`、召回 `0.7504`、重听 `0.85`；个性化方案响应显式降速与停顿扩展后均时长 `16.936 s`、召回 `0.7438`、重听 `0.90`。
- **4C 顺序执行 vs 并行流水调度（`N=20`）**：将 B/D 旁路与 C 对话调度并行并配合 E 分段流式首块播报，端到端首段响应延迟 P50 从 `419.13 ms` 降至 **`81.06 ms`（降幅 80.66%）**、P90 从 `542.87 ms` 降至 **`121.80 ms`**，全程 **0 欠载**。
- **4D 单模块 E vs 五模块并发（A+B+C+D+E 同时执行）**：`threads=2` 时进程 CPU 从 `8.3%` 升至 `26.4%`，E 合成 RTF P50 仅由 `0.04` 变为 `0.05`（TTFA P50 `90.62 -> 104.76 ms`）；`threads=4` 时 CPU 从 `16.2%` 升至 `39.0%`，RTF P50 由 `0.03` 变为 `0.04`（TTFA P50 `76.05 -> 99.69 ms`），无播放欠载。
- **4E 50 轮连续稳定性压力测试（10 会话 × 5 轮）**：完成率 **`50/50 (100%)`**，成功恢复 2 次注入播放故障，质量自检全链路触发 50 次，医生端授权交接 `10/10` 全部一致，前 10 轮至后 10 轮单轮总耗时由 `1634.09 ms` 稳定收敛至 `1347.71 ms`，进程 RSS 内存仅增长 **`14.93 MB`**（`1808.57 MB -> 1817.88 MB`）。

![方向 04 调度加速、五模块并发与 50 轮稳定性曲线](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/p3_fig6_system_and_stress.png)

### 5.2 四端合一本地交互终端实机运行截图

以下 4 张截图均来自真实浏览器访问本地 `http://127.0.0.1:8766` 服务并完成交互操作后的实机渲染画面（零控制台报错、零请求失败）：

1. **适老化患者交互端（`/patient`）**：点击“说慢一点”后，语速徽标由 `1.00×` 实时更新为 `0.92×`，同步高亮关键医疗字段字幕并刷新音频轨。
   ![患者端实机截图](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/ui_patient.png)
2. **医生端预问诊工作台（`/doctor`）**：仅展示经授权交接版本 `V3`（4/5 字段 confirmed，含来源标签 `患者自述 / 患者更正 / 已确认既往史 / 未确认` 与 `V1→V2→V3` 变更记录），支持一键撤销/清屏，严格隔离 B/D 原始隐私指标。
   ![医生端实机截图](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/ui_doctor.png)
3. **整机实时运行与性能监控端（`/monitor`）**：实时呈现 A–E 五模块状态、真实 `live_monitor_trace.jsonl` 轮次时间轴（`TTS P50=333.12 ms · P90=508.31 ms · RTF=0.04`）、`psutil` CPU (`7.3%`) 与进程 RSS (`1653.7 MB`)。
   ![监控端实机截图](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/ui_monitor.png)
4. **离线 TTS 实时实验工作台（`/workbench`）**：真实点击触发 Matcha 合成 + 自适应清晰语 + 双 ASR 核验闭环，返回 `RTF=0.0404 (216.59ms)`、关键字段召回 `83.3%`、`CER=0.0653 · 核验通过`、RSS `1647.8 MB` 及实时波形与功率谱密度 Canvas 对比图。
   ![实验工作台实机截图](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/ui_workbench.png)

---

## 六、自动化测试回归验证与复现命令

- **回归测试结果**：运行 `/Users/mac/miniforge3/envs/speech-e/bin/pytest e_module/tests integration/tests -v`，全部 **`55 passed in 18.84s`**（包含原有全部 48 项测试与新增 7 项 [test_phase3_modules.py](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/tests/test_phase3_modules.py) 核心功能与 HTTP 端到端测试）。
- **复现命令汇总**：

```bash
# 1. 模型与语料/噪声库准备
/Users/mac/miniforge3/envs/speech-e/bin/python e_module/fetch_models.py --backend phase3
/Users/mac/miniforge3/envs/speech-e/bin/python e_module/phase3_datasets.py

# 2. 串行运行方向 01–04 完整实验与盲听包
/Users/mac/miniforge3/envs/speech-e/bin/python e_module/exp_phase3_quantization.py --threads 2
/Users/mac/miniforge3/envs/speech-e/bin/python e_module/exp_phase3_adaptive_speech.py --threads 2
/Users/mac/miniforge3/envs/speech-e/bin/python e_module/listening_eval.py --phase3 --threads 2
/Users/mac/miniforge3/envs/speech-e/bin/python e_module/exp_phase3_quality_guard.py --threads 2
/Users/mac/miniforge3/envs/speech-e/bin/python e_module/exp_phase3_system.py --threads 2

# 3. 绘图与启动四端合一实时交互平台
/Users/mac/miniforge3/envs/speech-e/bin/python e_module/plot_phase3_figures.py
/Users/mac/miniforge3/envs/speech-e/bin/python e_module/multimodal_app.py --demo-seed --port 8766

# 4. 全量回归测试
/Users/mac/miniforge3/envs/speech-e/bin/pytest e_module/tests integration/tests -v
```
