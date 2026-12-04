# E 模块第三阶段数据集 × 方法实测矩阵（Darwin / arm64，threads=2）

> 注：所有组内新测样本均为固定文本、关闭缓存（`use_cache=False`）、同线程数（`threads=2`）下的实测数据；标贝（Biaobei）栏沿用第一阶段 99 句真值 DTW-MCD 口径。

## 1. 数据集 × 合成后端主矩阵

| 方法 / 后端 | 标贝已有样本 (99 句) | 本组短补问 (N=6) | 本组多字段确认 (N=8) | 本组长 FAQ (N=5) | AISHELL-3 公开句 (N=10) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| tacotron2 (22050 Hz, 52.99 MB, PeakRSS=752.44 MB) | MCD=29.9164 dB, P50=327.63 ms, Size=52.99 MB | N=6 (fail=0), P50=305.08 ms / P90=420.45 ms, RTF=0.16 | N=8 (fail=0), P50=949.94 ms / P90=1025.37 ms, RTF=0.14 | N=5 (fail=0), P50=1366.74 ms / P90=1639.12 ms, RTF=0.15 | N=10 (fail=0), P50=760.0 ms / P90=804.75 ms, RTF=0.15 |
| matcha_vocos (22050 Hz, 123.51 MB, PeakRSS=646.47 MB) | 同 Baker 训练集来源（可做同文本对照，不跨源报真值 MCD） | N=6 (fail=0), P50=74.23 ms / P90=111.16 ms, RTF=0.04 | N=8 (fail=0), P50=296.02 ms / P90=323.44 ms, RTF=0.04 | N=5 (fail=0), P50=382.79 ms / P90=422.44 ms, RTF=0.04 | N=10 (fail=0), P50=184.5 ms / P90=201.83 ms, RTF=0.04 |
| vits_aishell3 (8000 Hz, 29.07 MB, PeakRSS=554.3 MB) | 跨训练集（AISHELL-3 训练） | N=6 (fail=0), P50=104.61 ms / P90=136.94 ms, RTF=0.07 | N=8 (fail=0), P50=342.76 ms / P90=422.31 ms, RTF=0.06 | N=5 (fail=0), P50=419.84 ms / P90=521.46 ms, RTF=0.05 | N=10 (fail=0), P50=223.07 ms / P90=241.73 ms, RTF=0.05（注：模型训练源自 AISHELL-3） |

## 2. 整句合成 vs 分段流水线首段先播对照（多字段确认 + 长 FAQ，N=13）

| 后端 | 整句首播就绪 P50/P90 (ms) | 分段首播就绪 P50/P90 (ms) | 计划内语义停顿均值 (ms) | 额外等待空档均值 (ms) | 欠载次数 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| tacotron2 | 999.74 / 1592.96 | 313.19 / 606.79 | 603.077 | 0.0 | 0 |
| matcha_vocos | 323.01 / 402.19 | 69.47 / 94.56 | 701.538 | 0.0 | 0 |
| vits_aishell3 | 418.8 / 465.71 | 83.87 / 102.32 | 701.538 | 0.0 | 0 |

## 3. 三种适老播报风格对照（多字段确认 N=8，客观声学 + Zipformer ASR 代理，非真人试听）

| 后端 | 播报风格 | 均值时长 (s) | 清晰频段能量比 (dB) | Zipformer 干净字段召回代理 | Zipformer 老人噪声信道代理 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| tacotron2 | default | 6.169 | -11.658 | 0.875 | 0.875 |
| tacotron2 | slow_uniform | 7.178 | -11.793 | 0.875 | 0.875 |
| tacotron2 | field_protected | 6.212 | -8.256 | 0.819 | 0.85 |
| matcha_vocos | default | 6.243 | -10.99 | 0.746 | 0.802 |
| matcha_vocos | slow_uniform | 6.831 | -10.842 | 0.812 | 0.812 |
| matcha_vocos | field_protected | 7.193 | -7.718 | 0.819 | 0.777 |
| vits_aishell3 | default | 5.101 | -12.962 | 0.329 | 0.262 |
| vits_aishell3 | slow_uniform | 5.624 | -13.375 | 0.371 | 0.406 |
| vits_aishell3 | field_protected | 6.192 | -10.094 | 0.323 | 0.223 |

对应原始 JSON 数据：`phase3_backend_benchmark_arm64.json`
