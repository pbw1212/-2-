# 语音交互系统 E 模块第三阶段技术与实验总报告

> **阶段定位**：在第一阶段（Tacotron2 量化与离线清晰语基础）与第二阶段（Matcha/VITS 选型、语义前规划与树莓派物理闭环）的基础上，第三阶段聚焦四大核心研究方向：**（01）端侧 TTS 模型异构量化与多目标优化**、**（02）环境/用户/语义感知的多策略自适应清晰语**、**（03）医疗语音 TTS-ASR 闭环质量自检与 Fail-Closed 纠错**、**（04）四端协同多模态适老交互终端与系统级基准**。  
> **评测口径与实验边界声明**：本文档为完整的本地技术评测与工程验收存档，完整保留实验环境、配置、统计口径与局限性。方向 01–04 全部定量实验均运行于 **Darwin arm64（Apple Silicon，ONNX Runtime + Sherpa-ONNX，默认 `threads=2`）** 离线环境，尚未安排树莓派 ARM64 板端复测；所有客观可懂度指标（CER / 字段召回 / KER / 否定与数字准确率）均采用 **Zipformer + SenseVoice** 双离线 ASR 代理评估，不能直接等同于真人听觉主观音质（MOS）；组内真人盲听与 3B 标疑样本人工复核列保留 `PENDING_HUMAN_REVIEW`，不以程序输出替代人工标注。

---

## 零、交付索引与成果清单

- **方向 01 实验报告与原始数据**：[exp1_quantization_and_models.md](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/exp1_quantization_and_models.md) ｜ [exp1_quantization_and_models.json](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/exp1_quantization_and_models.json)
- **方向 02 实验报告与原始数据**：[exp2_adaptive_and_robustness.md](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/exp2_adaptive_and_robustness.md) ｜ [exp2_adaptive_and_robustness.json](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/exp2_adaptive_and_robustness.json)
- **方向 03 实验报告与审计表**：[exp3_quality_guard.md](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/exp3_quality_guard.md) ｜ [exp3_quality_guard.json](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/exp3_quality_guard.json) ｜ [real_tts_flagged_review.csv](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/real_tts_flagged_review.csv)
- **方向 04 实验报告与追踪日志**：[exp4_system_eval.md](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/exp4_system_eval.md) ｜ [exp4_system_eval.json](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/exp4_system_eval.json) ｜ [live_monitor_trace.jsonl](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/live_monitor_trace.jsonl)
- **汇报精炼素材（PPT 撰稿专用）**：[E模块第三阶段汇报精炼素材.md](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/docs/E模块第三阶段汇报精炼素材.md)
- **高清实验图表（300 DPI）**：
  - [p3_fig1_quantization_comparison.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/p3_fig1_quantization_comparison.png)
  - [p3_fig2_pareto_frontier.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/p3_fig2_pareto_frontier.png)
  - [p3_fig3_acoustic_enhancement_and_eq.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/p3_fig3_acoustic_enhancement_and_eq.png)
  - [p3_fig4_noise_snr_heatmap.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/p3_fig4_noise_snr_heatmap.png)
  - [p3_fig5_quality_guard_tradeoff.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/p3_fig5_quality_guard_tradeoff.png)
  - [p3_fig6_system_and_stress.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/p3_fig6_system_and_stress.png)
- **四端实时交互验证截图**：
  - 患者交互端：[ui_patient.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/ui_patient.png)
  - 医生工作台：[ui_doctor.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/ui_doctor.png)
  - 整机性能监控：[ui_monitor.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/ui_monitor.png)
  - TTS 实验工作台：[ui_workbench.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/ui_workbench.png)

---

## 一、方向 01：端侧 TTS 模型异构量化与多目标性能优化

### 1.1 研究方法与控制变量设计
针对第二阶段主力架构 `Matcha + Vocos`（原始 FP32 合计 `123.51 MB`，单句声学 stage 平均 `410.18 ms`、声码+iSTFT `246.68 ms`、中位耗时 `665.61 ms`、`RTF P50 = 0.06`），在 `N=30` 临床医疗预问诊语句集（`clinic_medical Tier-2`，`threads=2`，`Darwin arm64` ONNX Runtime / Sherpa-ONNX 离线闭环）下开展纵向消融：
1. **声学模型与声码器独立 7 方案受控量化对照**：`FP32`、`FP16`、`Dynamic INT8 (逐张量)`、`Dynamic INT8 (逐通道)`、`Static INT8`（医疗句谱校准）、`Weight-only INT4`（MatMul 4-bit 权重量化）、`Mixed-Precision INT8`（敏感层如注意力投影/输出回归头与声码器首尾共振结构保留浮点，其余权重量化）。
2. **Matcha + Vocos 异构联合配置**：组合声学模型最优折中方案 `mixed_precision_int8`（`39.60 MB`）与声码器最优方案 `dynamic_int8_perchannel`（`14.01 MB`）。
3. **流匹配 ODE 采样步数与多声码器对照**：`steps ∈ {2, 3, 4, 6, 8}`（FP32 与 Mixed-INT8）及 `Vocos-22kHz` vs `HiFi-GAN v1/v2/v3`；扩充 `4` 个模型族、`7` 个预训练检查点、`10` 组模型/精度配置对比与多目标 Pareto 前沿分析。

### 1.2 核心定量实验结果

| 模块 / 配置方案 | 体积 (MB) | 声学均值 (ms) | 声码+iSTFT (ms) | 总耗时 P50 (ms) | RTF P50 | 双 ASR CER | 双 ASR KER | 兼容状态 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `Matcha + Vocos (FP32 基线, steps=3)` | 123.51 | 410.18 | 246.68 | 665.61 | 0.06 | 4.77% | 14.56% | 通过 |
| `FP16` (Matcha `37.28` / Vocos `25.72`) | 63.00 | — | — | — | — | — | — | ORT 算子失败 |
| `Matcha Static-INT8` (+ Vocos FP32) | 74.01 | 255.85 | ~246.7 | — | 0.05 | 5.36% | 18.69% | 通过 |
| `Matcha Weight-INT4` (+ Vocos FP32) | 125.86 | 412.99 | ~246.7 | — | 0.06 | 4.82% | 17.03% | 通过 |
| `Matcha Mixed-INT8` (+ Vocos FP32) | 90.99 | 316.37 | ~246.7 | — | 0.05 | 5.13% | 16.42% | 通过 |
| `Vocos Dyn-INT8(逐通道)` (+ Matcha FP32) | 86.13 | 410.41 | **101.86** | 518.36 | 0.05 | 4.81% | 15.55% | 通过 |
| `Vocos Weight-INT4` (+ Matcha FP32) | 81.32 | 411.10 | 262.36 | 679.67 | 0.06 | 4.77% | 16.36% | 通过 |
| **异构联合量化 (`Mixed-INT8 + DynPC-INT8`)** | **53.61** (`-56.6%`) | 315.26 | **102.07** (`-58.6%`) | **420.44** | **0.04** | **5.41%** (`+0.64 pp`) | **19.25%** (`+4.69 pp`) | 通过 |

### 1.3 四项深化发现与边界口径
1. **低比特存储压缩不必然转化为 CPU 推理加速**：`Vocos Weight-INT4` 模型文件压至 `9.20 MB`（`5.59×`），但声码 stage 平均耗时 `262.36 ms` 反而慢于 `FP32`（`246.68 ms`）；`Matcha Weight-INT4` 体积增至 `74.47 MB`（`> FP32 72.12 MB`）且推理未加速；`Piper-INT8`（`17.79 MB`, `RTF 0.27`）与 `MeloTTS-INT8`（`51.04 MB`, `RTF 1.98`）也显著慢于各自 `FP32` 基线（`0.07` 与 `0.58`），表明整数/低比特在 CPU 上的收益受运行时算子核支持与反量化开销支配（具体算子级归因待进一步 profiler 验证）。
2. **异构组件差异化量化与精度代价界定**：声学解码保持敏感层浮点的 `Mixed-INT8`（`72.12 → 39.60 MB`）、声码器使用 `逐通道动态 INT8`（`51.39 → 14.01 MB`，耗时 `246.68 → 101.86 ms`，降幅 `-58.7%`），联合总体积压缩 `56.6%`（`123.51 → 53.61 MB`），RTF 从 `0.06` 降至 `0.04`（降幅约 `33.3%`，对应实时率倒数约 `1.50×` 加速）。**但必须明确：该方案并非无损压缩——双 ASR 代理 CER 上升 `0.64 pp`（`4.77% → 5.41%`），医疗关键字段错误率 KER 上升 `4.69 pp`（`14.56% → 19.25%`）**。
3. **ODE 步数并非越多越好**：`Matcha FP32` 在 `steps = 2 / 3 / 4 / 6 / 8` 下的声学阶段耗时线性上升（`282.16 → 410.13 → 543.95 → 794.08 → 1051.03 ms`），但双 ASR 代理指标未见单调改善（CER：`4.75% → 4.77% → 5.42% → 5.58% → 5.96%`；KER：`14.92% → 14.56% → 18.39% → 19.97% → 19.75%`）。当前条件下 `2–3 步`在速度与可懂度代理上取得更佳折中（流匹配带随机初值，结论限本实验观察）。
4. **Pareto 前沿与工程选型定位**：`10` 组模型配置在二维 `Speed(RTF)–CER` 上的严格 Pareto 最优前沿为 `{tacotron2_int8, matcha_steps3_fp32, matcha_steps2_fp32, piper_xiaoya_int8}`；`matcha_steps3_mixed_precision_int8`（`53.61 MB`, `RTF 0.04`, `CER 6.66%` / 临床子集 `5.41%`）未落入严格二维 `Speed–CER` 前沿，而是兼顾“体积 ≤55 MB + RTF 0.04 + 可接受医疗可懂度”的三维工程折中方案。对医疗高敏确认语句，推荐保留 `matcha_steps3_fp32`（`KER 14.56%`）并配合方向 03 闭环核验。

---

## 二、方向 02：环境/用户感知的自适应清晰语与多语料鲁棒性

### 2.1 算法升级：多策略选择器 v2 与独立盲环境感知
针对早期固定“全增强+慢读”策略在安静与轻度噪声下引发不必要畸变的问题，第二阶段与第三阶段初版对比揭示：无差别慢读会导致 Clean 与轻度噪声字段召回率严重下滑。方向 02 严格在 **Dev 分割（`clinic_t2_001–030` + 噪声文件前半段 `clip_split="dev"`）** 上校准并冻结 **多策略选择器 v2（Multi-Strategy Selector v2）**，再于严格不重叠的 **Held-out 留出集（`clinic_t2_031–060` + 噪声文件后半段 `clip_split="test"`）** 评测：
- **Dev 校准多策略路由**：
  - 常规环境按估算信噪比分层：`>=22 dB → raw`（天然语速 `1.0×`，零多余失真）；`14–22 dB → multiband_eq`（天然语速 `1.0×`）；`6–14 dB → noise_aware_eq`（天然语速 `1.0×`）；`<=6 dB → adaptive_clear_speech`（噪声感知 EQ + 温和 DRC `0.55` + 轻量关键字段慢读 `0.86×`）。
  - 老年听损信道（`elderly_channel`）：`>6 dB → fixed_hf_eq`（Dev `clean` `0.8358`、`20dB` `0.8428`、`10dB` `0.8242` 均最优）；`<=6 dB → adaptive_clear_speech`（Dev `5dB` `0.8008`、`0dB` `0.7403` 最优）。
  - 显式交互语义优先覆写：用户主动要求慢速触发 `personalized_slow`；重复重听（`>=2` 次）或病程更正字段触发 `reinforced_restate`；简短确认句压缩冗余停顿。
- **3.0s 窗独立盲感知（Blind Sensing）**：不输入真实 SNR 与环境标签，仅凭 RMS 计算 SNR 并在 Welch PSD（`nperseg=2048`）上依据 Dev 校准的频谱平坦度、`<100 Hz` 设备嗡声占比与 `300–1000 Hz` 语音共振峰能量比进行无先验分类。

### 2.2 核心定量结果（同波形、同评价器严格配对复跑 `--no-reuse-baselines`）

#### (1) Held-out 5×5 噪声×信噪比矩阵（22 个独立去重单元统计）
注：`white_noise / device_lowfreq / multi_talker / public_indoor` 共享 1 次 Clean 实测；`elderly_channel` Clean 单独施加 3.4 kHz 模拟老年低通滤波器，共 `22` 个独立测试单元（详细逐格数据见 [exp2_adaptive_and_robustness.md](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/exp2_adaptive_and_robustness.md)）。

| 系统方案 | 22 单元均值召回率 | 相对 `default` 均增益 | 持平/胜出 `default` 单元数 | `Clean` (共享*) | `white_noise @ 0 dB` | `elderly_channel @ 5 dB` | `elderly_channel @ 0 dB` |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| `default`（默认无增强） | 0.7795 | — | — | 0.8420 | 0.5633 | 0.7278 | 0.5894 |
| `fixed_clear_speech`（第二阶段固定方案） | 0.7556 | -2.39 pp | — | — | — | — | — |
| `adaptive_v1_always_full`（旧版恒定全增强） | 0.7446 | -3.49 pp | `5 / 22` | 0.7492 (`-9.28 pp`) | 0.7058 | 0.7578 | 0.6872 |
| **`adaptive_v2_oracle`（选择器 v2 · 已知环境）** | **0.7930** | **+1.35 pp** | **`15 / 22`** | **0.8420 (`+0.00 pp`)** | **0.6867 (`+12.34 pp`)** | **0.8247 (`+9.69 pp`)** | **0.6856 (`+9.62 pp`)** |
| **`adaptive_v2_blind`（选择器 v2 · 盲感知）** | **0.7963** | **+1.68 pp** | **`15 / 22`** | **0.8420 (`+0.00 pp`)** | **0.7236 (`+16.03 pp`)** | **0.8247 (`+9.69 pp`)** | **0.7033 (`+11.39 pp`)** |

#### (2) 跨 6 语料库与困难多音字泛化（`N=690`，含 `Biaobei / AISHELL-1 / AISHELL-3 / THCHS-30 / clinic_medical / medical_polyphone_hard`）
- `matcha_fp32` 跨语料双 ASR CER 稳定在 **`6.85%–12.86%`**（非源域 `AISHELL-1` 为 `7.62%`、`THCHS-30` 为 `12.63%`、`medical_polyphone_hard` 为 `8.35%`，医疗字段召回 `75.42%–80.39%`）。
- 量化折中版 `matcha_mixed_precision_int8` 泛化 CER 为 `5.62%–14.41%`（`clinic_medical 5.62%`、`polyphone_hard 7.82%`），`piper_xiaoya_fp32` 为 `4.39%–13.06%`，而 `vits_aishell3_8k` 在跨语料上 CER 高达 `30.36%–77.43%`（受 8 kHz 采样率、训练语料及结构综合限制）。

### 2.3 诚实局限性与技术洞察
1. **其余 `7/22` 轻微负增益单元分析**：`v2` 尚有 `7/22` 单元低于 `default`（幅度 `-0.09 pp` 至 `-2.95 pp`），主要集中在 `device_lowfreq @ 5 dB (-2.95 pp) / 0 dB (-1.88 pp)` 与 `multi_talker @ 5 dB (-2.31 pp) / 0 dB (-0.78 pp)`。结合 2A 数据可见，在 `public_indoor 5 dB` 上，保持 `1.0×` 天然语速的 `multiband_eq`（`0.8164`）与 `drc`（`0.8150`）均优于 `raw`（`0.8014`），而启用 `0.86×` 局部慢读的 `adaptive_clear_speech`（`0.7489`）在中等 SNR 非宽带噪声下反而破坏了原本稳定的韵律 cadence；`v2` 的分层逻辑虽然大幅将负退化率从 `v1` 的 `17/22` 压低至 `7/22` 并彻底消除 Clean 退化（`0.8420 == 0.8420`），但针对非宽带低频噪声的极低 SNR 阈值仍有进一步在纯频域 DRC 与慢读间解耦的空间。
2. **盲感知精度与真实听辨待补**：Held-out 20 个带噪单元上 **盲 SNR 估算 MAE 低至 `0.04 dB`**；4 类背景噪声分类准确率为 **`50.0%`**（注：Held-out 每类噪声在当前种子策略下仅抽取同一段基础噪声样本进行 SNR 缩放，等同于每类 `N=1` 样本点离散测试；而在 160 个多种子 Dev 混合样本上分类准确率为 **`71.9%`**）。因 SNR 主导路由机制相同，盲感知版本在 Held-out 矩阵上取得了与 Oracle 相近甚至略优的 `0.7963` 均值召回。当前缺少真人盲听 MOS 与真实复述测试。

---

## 三、方向 03：医疗语音 TTS-ASR 闭环质量自检与 Fail-Closed 纠错

### 3.1 系统架构与安全门控修正
针对医疗预问诊中“数字误读、否定词遗漏、药名偏音、句尾截断与静音削波”不可静默放行的临床安全需求，构建了包含**物理信号异常检测 + 医疗关键词归一化 + 双 ASR（SenseVoice 优先 + Zipformer 按需交叉复核）+ 分级选择性核验 + Fail-Closed 安全门控**的闭环质检模块：
1. **误报抑制与真实缺陷对齐**：将时间 regex 归一化扩展至“上午/下午/一刻/零五/两与二”，严格区分精确时刻（如 `08:00` 与 `08:30`）；新增否定极性反转规则（如参考含`没有吃药`而识别为`在吃药`直接判错）；对双 ASR 仅一方出现单音字/格式分歧而另一方命中关键字段的情况，结合跨 ASR 交叉核验抑制正常流量误报，同时保持静音 (`peak < 0.020 or active_rms < 0.010`) 与句尾拖尾截断检出。
2. **Fail-Closed 安全阻断落地整机**：在 `EModuleService` 与 `integration/stage2.py`（`--quality-guard {none, selective, full}`）中，当 Tier-2 关键医疗确认语音经过有界重合成（默认 `max_retries=2`）仍未通过核验时，系统严格阻止 `player.play()` 播放不安全音频并返回 `status="failed"`、`error_code="quality_guard_rejected"`、`needs_clarification=True`、`record_mutated=False`，由上层触发文本澄清或安全回退，绝不静默推进确认轮次。

### 3.2 核心定量实验结果

#### (1) 受控异常注入实验（`N=250`：正常 100 + 5 类注入异常各 30）

| 核验策略 | 异常检出率 (TPR) | 正常误报率 (FPR) | 重合成恢复率 | 关键字段最终正确率 | 正常流量均额外延迟 (ms) | 全量均额外延迟 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `no_check`（不核验） | 0.0% | 0.0% | 0.0% | 74.93% | 0.0 | 0.0 |
| `full_check_only`（全量仅标记） | 96.67% | 8.0% | 0.0% | 74.93% | 619.72 | 979.28 |
| `selective_check_only`（选择性仅标记） | 96.67% | **7.0%** | 0.0% | 74.93% | **501.10** | 931.83 |
| **`selective_check_resynth`（推荐闭环方案）** | **96.67%** | **7.0%** | **77.93%** | **90.17%** (`+15.24 pp`) | **625.99** | **1687.99** |
| `full_check_resynth`（全量+重合成） | 96.67% | 8.0% | 77.93% | 90.37% | 749.35 | 1737.34 |

- **各类别表现（`selective_check_resynth`）**：`truncation（句尾截断）` **`100.0%`**、`negation_omission（否定词遗漏）` **`100.0%`**、`medical_term_error（药名/科室错读）` **`100.0%`**、`signal_corruption（静音/削波/拖尾）` **`100.0%`**、`numeric_misread（数字/时间误读）` `83.33%`；正常对照误报率由早期初版 `16.0%` 降至 **`7.0%`**，正常流量平均额外核验代价由全量重合成的 `749.35 ms` 降至 `625.99 ms`（P90 `3007.40 ms`）。

#### (2) 未注入真实 TTS 语音独立审计（`N=150`：临床 120 + 多音字困难集 30）
- 在 `150` 条无人工注入的真实 TTS 合成音频中，共标疑 **`33` 条**（信号层 `0` 条；**双 ASR 一致判错 `23` 条**、单 ASR 转写偏差 `10` 条）。
- 对 33 条标疑语句执行局部重合成后，**`26 / 33`（`78.8%`）** 通过双 ASR 交叉核验；成功暴露并拦截真实 TTS 难词错误（如 `氨氯地平` 误读为 `阿绿蒂平/安绿地频`、`咽喉干痛` 误读为 `婴儿喉干痛`、`一片` 误读为 `乙片`、`10:30` 前置串音等）。
- 人工听审清单导出至 [real_tts_flagged_review.csv](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/phase3/real_tts_flagged_review.csv)，所有条目的 `manual_review_status` 均如实标记为 `PENDING_HUMAN_REVIEW`，区分双 ASR 误转写与真实发音缺陷尚需人工听审复核。

---

## 四、方向 04：四端协同多模态适老交互终端与系统级性能

### 4.1 真实 C+E 闭环四端联动原型
将单机只读页面升级为 `ThreadingHTTPServer` 驱动的真实状态机交互系统，通过统一 SQLite 持久化与实时 `JSONL` 事件遥测连通四端（全部通过真实浏览器点击交互、Console 0 报错与 SQLite 跨线程并发测试验证）：
1. **患者交互端 `/patient`**（[ui_patient.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/ui_patient.png)）：接入真实 `C 模块 DialogService` 与 `EModuleService`，支持大字号分段同步字幕高亮、关键字段/已更正字段高亮卡片、偏好持久化（实测点击`说慢一点`语速由 `1.00×` 降至 `0.92×` 并触发慢读音频重合成）、**“本机确认保存 → 患者授权医生查看”两步安全交接**，以及质量自检未通过时的 `QUALITY_BLOCKED` 阻断提示。
2. **医生工作台 `/doctor`**（[ui_doctor.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/ui_doctor.png)）：仅展示患者明确授权交接的摘要版本（实测 `/patient` 完成两步确认后实时同步展示 `previsit-41711d71313b (V4·已授权)`，同时保留未授权草稿隔离与 `V1→V2(两天→三天)→V3` 历史变更追溯），严格隔离 B/D 原始情感或声纹中间状态。
3. **整机实时监控 `/monitor`**（[ui_monitor.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/ui_monitor.png)）：直连 `live_monitor_trace.jsonl`，实时呈现 A–E 五模块状态、最近轮次“语音合成+质检”与“半双工播报门控”堆叠时间轴、进程 CPU（实测 `10.3%`）、RSS（`605.8 MB`）及 `0 欠载` 指示。
4. **离线 TTS 实验工作台 `/workbench`**（[ui_workbench.png](file:///Users/mac/Desktop/DEVELOP/code_brandnewme/speech-pro/e_module/outputs/figures/phase3/ui_workbench.png)）：支持模型/量化/策略/噪声/SNR/语速在线交互调参，真实调用 `Matcha+Vocos` 与双 ASR 自检核验（浏览器实测 `RTF = 0.0433 (231.54 ms)`、关键字段召回 `83.3%`、`双 ASR CER = 0.0653 · 核验通过`）并实时绘制时域振幅包络与 Welch 功率谱对比图及双通道音频试听。

### 4.2 系统级基准实验与严格口径界定

| 评测子项 | 核心指标对比 | 口径界定与真实解释 |
| :--- | :--- | :--- |
| **4A. 纯语音 vs 语音+字幕理论双通道**（`5 dB` 噪声，`N=30`） | 纯语音 ASR 字段召回 **`66.94%`**，模拟重听 `0.833`；双通道理论覆盖上界 **`87.78%`**（视觉卡片覆盖率 `100%`），模拟重听 `0.200` | `audio_only` 为 5 dB 噪声离线 ASR 代理实测；`87.78%` 为声学召回 `>=0.5` 且视觉卡片完整时的双通道理论互补上界，**非真人阅读试验** |
| **4B. 固定播报 vs 个性化 Selector v2**（`20` 用户/噪声画像） | 有效任务时长 **`15.985 s → 13.957 s`**（**-12.7%**）；模拟重听率 **`90% → 80%`**（**-10 pp**）；字段召回 **`75.88% → 80.00%`**（**+4.12 pp**） | 中性语义上下文下隔离验证用户语速/噪声自适应收益 |
| **4C. 顺序执行 vs 并行流水线调度**（`N=20`） | 局部调度+首段 TTFA：`P50 = 496.58 ms → 104.21 ms`（**-79.01%**）；`P90 = 608.27 → 159.67 ms`；欠载 `0` | 仅含本地 B 判停 + D FrameScorer/CAM++ ONNX 前向 + C 决策 + E 首段就绪耗时，不含实时 ASR 与物理扬声器出声，**不可与第二阶段树莓派 `4.28 s` 物理端到端响应直接对比** |
| **4D. 单模块 E vs 五模块代理并发** | `threads=2`：CPU `9.2% → 30.6%`，RSS `1653.66 → 1665.89 MB`，RTF `0.04 → 0.05`，TTFA `99.58 → 109.45 ms`；`threads=4`：CPU `18.5% → 43.0%`，RTF `0.03 → 0.05`，TTFA `81.30 → 121.42 ms` | 五模块为 A(Zipformer)/B(能量Detector)/C(DialogService)/D(CAM++特征张量)/E(Matcha) 代理并发负载，非完整物理声学前端+真实麦克风流 |
| **4E. 50 轮连续稳定性压力回归**（`10 会话 × 5 轮`） | 完成 **`48 / 50`（`96%`**，2 轮被 Fail-Closed 质量核验拦截阻断不安全播放）；故障恢复 `5` 次；质检触发 `48` 次；医生授权交接 **`10 / 10`**；前后 RSS `1720.79 → 1728.36 MB`（**+7.63 MB**）；前/后 10 轮单轮耗时 `4301.27 → 2395.13 ms` | `EModuleService` + 真实 Matcha + 质量核验 + **`MockAudioPlayer`** 回归（非物理扬声器长时老化试验） |

---

## 五、总结与后续交付边界

第三阶段在完全离线本地验证条件下完成了从“能稳定播报（第一、二阶段）”向“模型异构压缩权衡、环境/用户感知自适应策略、医疗安全闭环质检与四端多模态交互原型”的全面演进。后续仍需在最终硬件环境与真实患者代表群体上补充两项实测校验：（1）树莓派 ARM64 板端对 `Mixed-INT8 + DynPC-INT8`、选择性核验延迟及五模块全链路物理响应的复测；（2）组内盲听 MOS 采集与 `real_tts_flagged_review.csv` 中 `33` 条标疑音频的人工复核归因。
