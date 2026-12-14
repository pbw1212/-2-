# 方向 02：自适应清晰语音（多策略选择器 v2）、盲感知与多噪声/多语料鲁棒性报告（Darwin / arm64）

> **口径说明**：Dev (N=30, clip_split='dev') vs Held-out Test (N=30, clip_split='test') strictly separated; Clean ambient shared across 4 room noise rows (elderly_channel Clean evaluated with 3.4 kHz LPF); all objective scores use Zipformer+SenseVoice proxies.

## 2A. 6 种声学增强方法留出集（Held-out Test N=30）受控对比（统一响度对齐，zero clipping）

| 方法 | Clean 召回 | Multi-Talker 10dB | Public Indoor 5dB | Elderly 0dB | Clean CER | 削波率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 0.8428 | 0.8308 | 0.8014 | 0.6053 | 0.0667 | 0.0 |
| `fixed_hf_eq` | 0.8478 | 0.815 | 0.8108 | 0.6792 | 0.0671 | 0.0 |
| `multiband_eq` | 0.8395 | 0.8308 | 0.8164 | 0.6675 | 0.0667 | 0.0 |
| `noise_aware_eq` | 0.8503 | 0.8342 | 0.8081 | 0.6894 | 0.068 | 0.0 |
| `drc` | 0.8428 | 0.8233 | 0.815 | 0.7117 | 0.0689 | 0.0 |
| `adaptive_clear_speech` | 0.802 | 0.8025 | 0.7489 | 0.722 | 0.0645 | 0.0 |

## 2B. Dev vs Held-Out 多策略选择器 v2（含盲环境感知）5×5 噪声鲁棒性评测

- **多策略选择器 v2 路由规则（基于 Dev 分割校准）**：常规环境 `>=22 dB -> raw`（零不必要畸变）、`14–22 dB -> multiband_eq`（天然语速）、`6–14 dB -> noise_aware_eq`（天然语速）、`<=6 dB -> adaptive_clear_speech`（增强+轻量慢读）；`elderly_channel` 于 `>6 dB -> fixed_hf_eq`、`<=6 dB -> adaptive_clear_speech`；声学矩阵（2A/2B）聚焦声学策略本身，更正字段加重策略于 2D `S5` 单独验证。
- **独立盲感知统计（20 个带噪单元，3.0s 房间噪声音窗，无 known_snr/env_hint）**：SNR 估算 MAE = `0.04 dB`，噪声类别识别准确率 = `50.0%`。
- **22 个独立去重单元对比**（1 共享 Clean + 1 老年通道 Clean LPF + 20 带噪单元）：v1 恒定全增强严格胜出 `5/22`；**v2 多策略选择器（Oracle）持平/胜出 `15/22`，v2 盲感知（Blind）持平/胜出 `15/22`**。

### Dev 调优集关键体制核验（N=30 训练集内文本 + 前半段噪声）

| 条件 | 触发策略 | Default | 自适应 v1 | 多策略选择器 v2 |
| :--- | :--- | ---: | ---: | ---: |
| `clean` | `raw` | 0.8153 | 0.8145 | **0.8153** |
| `white_noise_20dB` | `multiband_eq` | 0.817 | 0.8208 | **0.8186** |
| `multi_talker_10dB` | `noise_aware_eq` | 0.8153 | 0.8286 | **0.812** |
| `public_indoor_5dB` | `adaptive_clear_speech` | 0.8261 | 0.81 | **0.7914** |
| `elderly_channel_0dB` | `adaptive_clear_speech` | 0.5808 | 0.7886 | **0.7403** |

### Held-Out Test：Adaptive v2 (Oracle) 实测矩阵与相对 Default 增益 Δ

| 环境类型 | Clean (共享*) | 20 dB | 10 dB | 5 dB | 0 dB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `white_noise` | 0.842 (+0.000) | 0.8536 (+0.020) | 0.7792 (+0.003) | 0.7361 (+0.010) | 0.6867 (+0.123) |
| `device_lowfreq` | 0.842 (+0.000) | 0.842 (+0.000) | 0.8439 (+0.006) | 0.7908 (-0.029) | 0.772 (-0.019) |
| `multi_talker` | 0.842 (+0.000) | 0.8242 (+0.004) | 0.8342 (+0.007) | 0.7714 (-0.023) | 0.7039 (-0.008) |
| `public_indoor` | 0.842 (+0.000) | 0.8214 (-0.011) | 0.8428 (+0.008) | 0.7858 (-0.007) | 0.7286 (+0.002) |
| `elderly_channel` | 0.8411 (-0.001) | 0.8439 (+0.005) | 0.7917 (+0.013) | 0.8247 (+0.097) | 0.6856 (+0.096) |

### Held-Out Test：Adaptive v2 (Blind 盲感知) 实测矩阵与相对 Default 增益 Δ

| 环境类型 | Clean (共享*) | 20 dB | 10 dB | 5 dB | 0 dB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `white_noise` | 0.842 (+0.000) | 0.8536 (+0.020) | 0.7792 (+0.003) | 0.7361 (+0.010) | 0.7236 (+0.160) |
| `device_lowfreq` | 0.842 (+0.000) | 0.842 (+0.000) | 0.8439 (+0.006) | 0.7908 (-0.029) | 0.772 (-0.019) |
| `multi_talker` | 0.842 (+0.000) | 0.8242 (+0.004) | 0.8342 (+0.007) | 0.7714 (-0.023) | 0.7039 (-0.008) |
| `public_indoor` | 0.842 (+0.000) | 0.8214 (-0.011) | 0.8428 (+0.008) | 0.7858 (-0.007) | 0.7478 (+0.021) |
| `elderly_channel` | 0.8411 (-0.001) | 0.8439 (+0.005) | 0.7917 (+0.013) | 0.8247 (+0.097) | 0.7033 (+0.114) |

> `*` 注：`white_noise / device_lowfreq / multi_talker / public_indoor` 的 Clean 单元共享同一次纯净环境实测数据；`elderly_channel` Clean 单元独立施加 3.4 kHz 老年听力低通滤波模拟。

## 2C. 5 大语料库与医疗多音字困难集跨数据集泛化评测（N=690）

| 模型 | 数据集 (N) | 训练语料关系 | CER | 字段召回 | 否定准确率 | 数字准确率 | 药名准确率 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| `matcha_fp32` | `biaobei` (100) | overlap:tacotron2_and_matcha_baker_train_source | 0.1286 | None | None | None | None |
| `matcha_fp32` | `aishell1` (200) | disjoint_from_baker_vits_aishell3_piper | 0.0762 | None | None | None | None |
| `matcha_fp32` | `aishell3` (120) | overlap_corpus:vits_aishell3_test_split | 0.0905 | None | None | None | None |
| `matcha_fp32` | `thchs30` (120) | disjoint_cross_corpus_mandarin | 0.1263 | None | None | None | None |
| `matcha_fp32` | `clinic_medical` (120) | in_house_synthetic_clinical_tier0 | 0.0685 | 0.8039 | 0.6833 | 0.9392 | 0.3667 |
| `matcha_fp32` | `medical_polyphone_hard` (30) | in_house_hard_clinical_polyphone_set | 0.0835 | 0.7542 | 1.0 | 0.9318 | 0.5833 |
| `matcha_mixed_precision_int8` | `biaobei` (40) | overlap:tacotron2_and_matcha_baker_train_source | 0.1209 | None | None | None | None |
| `matcha_mixed_precision_int8` | `aishell1` (40) | disjoint_from_baker_vits_aishell3_piper | 0.0689 | None | None | None | None |
| `matcha_mixed_precision_int8` | `aishell3` (40) | overlap_corpus:vits_aishell3_test_split | 0.1113 | None | None | None | None |
| `matcha_mixed_precision_int8` | `thchs30` (40) | disjoint_cross_corpus_mandarin | 0.1441 | None | None | None | None |
| `matcha_mixed_precision_int8` | `clinic_medical` (40) | in_house_synthetic_clinical_tier0 | 0.0562 | 0.7813 | None | 0.9 | None |
| `matcha_mixed_precision_int8` | `medical_polyphone_hard` (30) | in_house_hard_clinical_polyphone_set | 0.0782 | 0.7444 | 1.0 | 0.9432 | 0.5417 |
| `piper_xiaoya_fp32` | `biaobei` (40) | overlap:tacotron2_and_matcha_baker_train_source | 0.1306 | None | None | None | None |
| `piper_xiaoya_fp32` | `aishell1` (40) | disjoint_from_baker_vits_aishell3_piper | 0.0854 | None | None | None | None |
| `piper_xiaoya_fp32` | `aishell3` (40) | overlap_corpus:vits_aishell3_test_split | 0.0996 | None | None | None | None |
| `piper_xiaoya_fp32` | `thchs30` (40) | disjoint_cross_corpus_mandarin | 0.1272 | None | None | None | None |
| `piper_xiaoya_fp32` | `clinic_medical` (40) | in_house_synthetic_clinical_tier0 | 0.0439 | 0.757 | None | 0.9 | None |
| `piper_xiaoya_fp32` | `medical_polyphone_hard` (30) | in_house_hard_clinical_polyphone_set | 0.0801 | 0.7333 | 1.0 | 0.9394 | 0.4583 |
| `vits_aishell3_8k` | `biaobei` (40) | overlap:tacotron2_and_matcha_baker_train_source | 0.7743 | None | None | None | None |
| `vits_aishell3_8k` | `aishell1` (40) | disjoint_from_baker_vits_aishell3_piper | 0.3679 | None | None | None | None |
| `vits_aishell3_8k` | `aishell3` (40) | overlap_corpus:vits_aishell3_test_split | 0.3788 | None | None | None | None |
| `vits_aishell3_8k` | `thchs30` (40) | disjoint_cross_corpus_mandarin | 0.5144 | None | None | None | None |
| `vits_aishell3_8k` | `clinic_medical` (40) | in_house_synthetic_clinical_tier0 | 0.3036 | 0.5486 | None | 0.75 | None |
| `vits_aishell3_8k` | `medical_polyphone_hard` (30) | in_house_hard_clinical_polyphone_set | 0.5357 | 0.2361 | 0.7143 | 0.4356 | 0.0 |

## 2D. 7 类环境/用户/语义自适应场景决策验证（Selector v2）

| 场景 | 模式 / 策略 | 常规/关键/更正语速 | 停顿(主/键 ms) | 6频带增益(dB) | 时长(s) | 削波率 |
| :--- | :--- | :---: | :---: | :--- | ---: | ---: |
| 安静环境常规提示 | `natural` / `raw` | 1.0 / 1.0 / 0.92 | 180 / 140 | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | 4.9109 | 0.0 |
| 多人交谈背景 | `clear` / `noise_aware_eq` | 1.0 / 1.0 / 0.9 | 260 / 200 | [-2.48, 0.24, 0.99, 1.46, 1.33, 0.6] | 9.7903 | 0.0 |
| 用户主动要求慢一点 | `clear` / `personalized_slow` | 0.86 / 0.774 / 0.731 | 240 / 200 | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | 12.6774 | 0.0 |
| 用户反复要求重听 | `reinforced_restate` / `reinforced_restate` | 0.865 / 0.771 / 0.714 | 320 / 260 | [-2.3, 0.2, 1.11, 1.4, 1.18, 0.52] | 14.8237 | 0.0 |
| 患者更正病程突出字段 | `reinforced_restate` / `reinforced_restate` | 0.92 / 0.82 / 0.76 | 320 / 260 | [-1.5, 0.5, 1.8, 3.0, 2.5, 1.0] | 9.4673 | 0.0 |
| 简短确认减少冗余停顿 | `natural` / `raw` | 1.0 / 1.0 / 0.92 | 120 / 120 | [0.0, 0.0, 0.0, 0.0, 0.0, 0.0] | 2.4939 | 0.0 |
| 极端噪声环境联合清晰语 | `clear` / `adaptive_clear_speech` | 0.96 / 0.86 / 0.8 | 260 / 210 | [-3.2, 0.4, 1.66, 2.43, 2.22, 1.0] | 6.8042 | 0.0 |
