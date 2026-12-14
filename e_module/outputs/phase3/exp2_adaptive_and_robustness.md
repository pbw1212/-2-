# 方向 02：自适应清晰语音、声学增强对照与多噪声/多语料鲁棒性报告（Darwin / arm64）

> 注：所有客观指标均使用 **双独立 ASR 代理（Zipformer RNN-T + SenseVoice CTC INT8）** 与 **真实 DEMAND/MUSAN 噪声池** 实测，与真人主观盲听严格区隔。

## 2A. 6 种声学增强方法受控对比（N=40 医疗确认句，统一响度对齐）

| 方法 | Clean 召回 | Multi-Talker 10dB | Public Indoor 5dB | Elderly 0dB | Clean CER | 削波率 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `raw` | 0.849 | 0.8429 | 0.8011 | 0.6121 | 0.0667 | 0.0 |
| `fixed_hf_eq` | 0.849 | 0.8498 | 0.8238 | 0.6867 | 0.0666 | 0.0 |
| `multiband_eq` | 0.8546 | 0.8573 | 0.8254 | 0.6552 | 0.0682 | 0.0 |
| `noise_aware_eq` | 0.8442 | 0.85 | 0.8342 | 0.6944 | 0.0668 | 0.0 |
| `drc` | 0.8404 | 0.8398 | 0.8342 | 0.6748 | 0.07 | 0.0 |
| `adaptive_clear_speech` | 0.7913 | 0.76 | 0.7625 | 0.7069 | 0.0708 | 0.0 |

## 2B. 5 噪声环境 × 5 信噪比鲁棒性矩阵（关键字段双 ASR 召回率）

### Adaptive Clear Speech 实测矩阵 (N=40)

| 环境类型 | Clean | 20 dB | 10 dB | 5 dB | 0 dB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `white_noise` | 0.7913 | 0.7629 | 0.7769 | 0.7538 | 0.6269 |
| `device_lowfreq` | 0.7913 | 0.7546 | 0.76 | 0.7935 | 0.7448 |
| `multi_talker` | 0.7913 | 0.7415 | 0.76 | 0.7506 | 0.7496 |
| `public_indoor` | 0.7913 | 0.7538 | 0.7494 | 0.7625 | 0.7436 |
| `elderly_channel` | 0.7644 | 0.785 | 0.7752 | 0.7508 | 0.7069 |

### 相对 Default 基线提升量 Δ（Adaptive − Default）

| 环境类型 | Clean | 20 dB | 10 dB | 5 dB | 0 dB |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `white_noise` | -0.0570 | -0.0819 | -0.0087 | +0.0098 | +0.0644 |
| `device_lowfreq` | -0.0570 | -0.0746 | -0.0773 | -0.0290 | -0.0552 |
| `multi_talker` | -0.0570 | -0.0964 | -0.0854 | -0.0836 | +0.0671 |
| `public_indoor` | -0.0570 | -0.0941 | -0.0873 | -0.0348 | -0.0056 |
| `elderly_channel` | -0.0760 | -0.0467 | -0.0333 | +0.0104 | +0.0917 |

## 2C. 5 大语料库与医疗多音字困难集跨数据集泛化评测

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

## 2D. 7 类环境/用户/语义自适应场景决策验证

| 场景 | 策略模式 | 常规/关键/更正语速 | 停顿(主/键 ms) | 6频带增益(dB) | 时长(s) | 削波率 |
| :--- | :--- | :---: | :---: | :--- | ---: | ---: |
| 安静环境常规提示 | `natural` | 1.0 / 0.94 / 0.84 | 180 / 140 | [0.0, 0.0, 0.5, 1.2, 1.0, 0.0] | 5.1069 | 0.0 |
| 多人交谈背景 | `clear` | 0.98 / 0.78 / 0.76 | 260 / 210 | [-2.48, 0.24, 0.97, 1.45, 1.33, 0.6] | 13.0786 | 0.0 |
| 用户主动要求慢一点 | `clear` | 0.791 / 0.671 / 0.654 | 260 / 210 | [0.0, 0.0, 0.5, 1.2, 1.0, 0.0] | 15.106 | 0.0 |
| 用户反复要求重听 | `reinforced_restate` | 0.846 / 0.705 / 0.677 | 320 / 260 | [-0.72, 0.16, 1.04, 1.35, 1.21, 0.5] | 9.6461 | 0.0 |
| 患者更正病程突出字段 | `reinforced_restate` | 0.9 / 0.75 / 0.72 | 320 / 260 | [0.0, 0.0, 0.5, 1.2, 1.0, 0.0] | 9.1892 | 0.0 |
| 简短确认减少冗余停顿 | `natural` | 1.0 / 0.94 / 0.84 | 120 / 120 | [0.0, 0.0, 0.5, 1.2, 1.0, 0.0] | 2.5484 | 0.0 |
| 多信息长回复语义分块 | `clear` | 0.98 / 0.78 / 0.76 | 260 / 210 | [-0.9, 0.2, 0.88, 1.42, 1.56, 1.33] | 12.8512 | 0.0 |
