# E 模块第二阶段验收记录与第三阶段树莓派实机清单

> 记录基线提交：`14c8f9f`（板端报告来自 `5945fe0`）及第二阶段本地完善提交。严格区分 **树莓派 4B `aarch64` 实机实测**、**Mac `arm64` 本地受控实验** 与 **待上板/待人工验证项**。

---

## 一、第二阶段验收台账（截至 2026-12-05）

| 验收项目 | 所属阶段要求 | 当前状态 | 实测平台与关键证据 | 说明与缺失边界 |
| :--- | :--- | :--- | :--- | :--- |
| Tacotron2 树莓派上板与真实外放 | 第二阶段必做 | **已完成** | 树莓派 4B (`aarch64`, `plughw:2,0`)；[`phase2_verify_tacotron2_aarch64.json`](../e_module/outputs/phase2_verify_tacotron2_aarch64.json) | 7/7 门控与重试通过，RTF 1.12–1.23 |
| Matcha+Vocos / VITS 扩展上板 | 第三阶段（提前完成） | **已完成** | 树莓派 4B (`aarch64`, `plughw:2,0`)；[`phase2_verify_matcha_vocos_aarch64.json`](../e_module/outputs/phase2_verify_matcha_vocos_aarch64.json)、[`phase2_verify_vits_aishell3_aarch64.json`](../e_module/outputs/phase2_verify_vits_aishell3_aarch64.json) | 两后端均 7/7 通过真实外放验收 |
| T03 早到上下文 + 失败重试修复 | 第二阶段必做 | **已完成** | 树莓派 4B 协议轨迹 [`phase2_verify_matcha_vocos_aarch64_protocol.jsonl`](../e_module/outputs/phase2_verify_matcha_vocos_aarch64_protocol.jsonl) + 单测 | 早到上下文暂存、失败闭麦、新 `reply_id` 重试后单次开麦 |
| 板端启动与验收文档 | 第二阶段必做 | **已完成** | [`docs/E模块板端启动与验收说明.md`](E模块板端启动与验收说明.md) | 含硬件枚举、环境变量、离线下载与全链路命令 |
| 三后端同输入 29 句树莓派对照矩阵 | 第三阶段（提前完成） | **已完成** | 树莓派 4B 4 线程；[`phase3_matrix_aarch64.md`](../e_module/outputs/phase3_matrix_aarch64.md) | 短补问、多字段确认、长 FAQ、AISHELL-3 失败数均为 0 |
| 整句 vs 分段先播 & 欠载实测 | 第三阶段（提前完成） | **已完成** | 树莓派 4B (`N=13`)；Matcha 首播 `3.94 s → 0.92 s`（-76.6%，0 欠载） | 证明 `RTF < 1` 为零卡顿前提（Tacotron2 11 次欠载） |
| 物理声学闭环时延初测（A-C-E） | 第二阶段延伸 | **部分完成** | 树莓派 4B ReSpeaker + 3.5 mm 外放；[`physical_e2e_latency_aarch64.json`](../e_module/outputs/physical_e2e_latency_aarch64.json) | 3 轮均值 `4.28 s`（0 欠载/0 自录）；当前为测试语音激发，样本仅 3 轮且缺真实改口/FAQ |
| 独立进程内存剖析代码修复 | 第二阶段审计修复 | **部分完成** | Mac `arm64` 验证 [`memory_profile_arm64.json`](../e_module/outputs/memory_profile_arm64.json)（ONNX 零导入 PyTorch） | 代码已修并验证通过，**树莓派板端纯净内存待上板复测** |
| 适老播报消融与等时长受控实验 | 第二阶段新增研究 | **已完成（Mac 本地）** | Mac `arm64`；[`exp_ablation_equal_duration_arm64.md`](../e_module/outputs/exp_ablation_equal_duration_arm64.md) | 仅限 Matcha 客观声学与 Zipformer ASR 代理，不能替代真人盲听 |
| 医生端只读摘要页实现与真实截图 | 第三阶段（提前完成） | **已完成（本地 UI）** | [`doctor_summary_app.py`](../e_module/doctor_summary_app.py)；3 张真实网页截图在 `e_module/outputs/figures/doctor_ui_*.png` | 完整包含档案候选/偏好的 T06 全业务流待第三阶段联调 |
| 软件层回归（含 T01–T04 与 B/D 容错） | 第二阶段必做 | **已完成** | `conda run -n speech-e pytest e_module/tests integration/tests -v`（48/48 通过）；D 模块 24/24 通过 | 模拟播放器/识别器回归全绿，板端物理全场景待补 |
| 真人盲听主观测评（12 句去标签包） | 第三阶段必做 | **待人工听测** | 盲听包已就绪：[`listening_pack/index.html`](../e_module/outputs/listening_pack/index.html) 与 [`README_听测说明.md`](../e_module/outputs/listening_pack/README_听测说明.md) | 严禁自动模拟评分，需招募受试者实测填写 |
| 板端短句/确认句音频与断网冷启动日志归档 | 第二阶段验收材料 | **待板端复测** | 目前仓库仅含 `*_arm64/wavs` | 需在树莓派实机拷贝 `*_aarch64` 录音与物理断网重启日志 |

---

## 二、第二阶段可复现本地实验命令清单

```bash
# 1. 全部单元与集成回归（48 项）
conda run -n speech-e pytest e_module/tests integration/tests -v

# 2. 修复后的独立进程内存剖析（零 torch 污染验证）
conda run -n speech-e python e_module/benchmark_phase3.py --memory-only --threads 2

# 3. 适老播报 9 组消融与近似等时长受控实验（Matcha+Vocos，统一 RMS 对齐）
conda run -n speech-e python e_module/exp_clear_speech_ablation.py --threads 2

# 4. 生成去标签响度对齐盲听测试包
conda run -n speech-e python e_module/listening_eval.py --backend matcha_vocos --generate

# 5. 生成第二阶段全套 7 张高清实验图表
conda run -n speech-e python e_module/plot_stage2_figures.py
```

---

## 三、第三阶段树莓派实机待办清单（第二类：需携带硬件执行）

### 1. 硬件证据与第二阶段档案补齐
- [ ] 拍摄树莓派 4B、ReSpeaker 6-Mic 阵列与 3.5 mm / USB 扬声器实机连接照片。
- [ ] 在树莓派录制并保存 `uname -a`、`aplay -l`、`arecord -l` 及启动终端截图。
- [ ] 执行断网冷启动实测（拔掉网线/关闭 Wi-Fi 后冷启服务），保存完整启动与首轮交互日志。
- [ ] 拷回三后端在树莓派合成的短补问/确认句 WAV（`phase2_verify_*_aarch64/wavs/`）与真实麦克风录下的扬声器外放物理录音。

### 2. 树莓派纯净内存与 CPU 资源竞争复测
- [ ] 在树莓派运行纯净内存剖析，替换旧的 `1027.8 MB` 污染口径：
  ```bash
  python e_module/benchmark_phase3.py --memory-only --threads 4
  ```
- [ ] 实测 A-C-E 及 A–E 五模块同时驻留运行时的常驻内存（RSS）与整机峰值内存，核查 Matcha+Vocos 在多模块并发 CPU 竞争下是否新增欠载（underrun）。

### 3. T01–T04 物理声学完整回归与扩大端到端实验
- [ ] 补跑 **T01**（断网冷启动 + 唤醒 + 真实语音提问离线 FAQ，验证无写库）。
- [ ] 补跑 **T02**（真实语音先说“两天”再改口“三天”，朗读最新版并保存）。
- [ ] 补跑 **T03**（在 A-C-E 完整链路中复测注入播报失败 + 同轮重试 + 单次开麦）。
- [ ] 补跑 **T04**（真实静音超时 `no_input`、明确语音取消“不约了”零写库、重放旧会话拦截）。
- [ ] 扩大物理声学闭环测试至 **20–30 轮以上**（覆盖不同说话人与安静/背景噪声条件），输出均值、P50、P90、最大值与自录误触发率统计。
- [ ] 联合 A 模块定位并协同优化占整机耗时约 72.8% 的端点判停与识别收尾延迟。

### 4. 五模块整机板端联调与完整 T06 医生端验收
- [ ] 接入 B（语流情感旁路）与 D（声纹候选与声音事件旁路），运行 **T05** 拆问、本人咳嗽核实与旁人咳嗽隔离回归。
- [ ] 完整跑通 **T06**：唤醒与档案确认 → 说出偏好 → FAQ 插问接回 → 改口更正 → 朗读最新版确认 → 患者授权 → 同设备浏览器（`doctor_summary_app.py`）展示同版本摘要 → 撤销授权/清屏，截取真实树莓派界面图并留存交接日志。

### 5. 真人盲听复述评测与最终整机交付
- [ ] 使用 `e_module/outputs/listening_pack/index.html` 组织 **5–10 位组员初测**（条件允许时单列老年听者组），导出评分 JSON 后汇总统计字段复述正确率、自然度 MOS（均值 ± 标准差）及高频漏听字段：
  ```bash
  python e_module/listening_eval.py --score listening_response_*.json --key e_module/outputs/listening_pack/answer_key.json
  ```
- [ ] 在树莓派最终扬声器与固定音量下对入选配置做代表性现场复测验证。
- [ ] 冻结全部模型版本、配置文件与依赖清单，按“断网启动与唤醒 → 插问接回 → 改口与最新版确认 → 授权交接与医生端同版本展示”录制约 **2 分钟整机演示视频**，完成 12 月 18 日终期提交。
