# E 模块第三阶段数据集 × 方法实测矩阵（Linux / aarch64，threads=4）

> 注：所有组内新测样本均为固定文本、关闭缓存（`use_cache=False`）、同线程数（`threads=4`）下的实测数据；标贝（Biaobei）栏沿用第一阶段 99 句真值 DTW-MCD 口径。

## 1. 数据集 × 合成后端主矩阵

| 方法 / 后端 | 标贝已有样本 (99 句) | 本组短补问 (N=6) | 本组多字段确认 (N=8) | 本组长 FAQ (N=5) | AISHELL-3 公开句 (N=10) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| tacotron2 (22050 Hz, 52.99 MB, PeakRSS=804.18 MB) | MCD=29.9164 dB, P50=327.63 ms, Size=52.99 MB | N=6 (fail=0), P50=2318.6 ms / P90=3198.39 ms, RTF=1.23 | N=8 (fail=0), P50=7481.24 ms / P90=8244.34 ms, RTF=1.12 | N=5 (fail=0), P50=10546.29 ms / P90=12822.01 ms, RTF=1.14 | N=10 (fail=0), P50=5946.05 ms / P90=6188.05 ms, RTF=1.16 |
| matcha_vocos (22050 Hz, 123.51 MB, PeakRSS=1027.8 MB) | 同 Baker 训练集来源（可做同文本对照，不跨源报真值 MCD） | N=6 (fail=0), P50=920.88 ms / P90=1295.05 ms, RTF=0.48 | N=8 (fail=0), P50=3676.04 ms / P90=4027.89 ms, RTF=0.47 | N=5 (fail=0), P50=4562.75 ms / P90=5200.26 ms, RTF=0.44 | N=10 (fail=0), P50=2187.72 ms / P90=2370.77 ms, RTF=0.43 |
| vits_aishell3 (8000 Hz, 29.07 MB, PeakRSS=1027.8 MB) | 跨训练集（AISHELL-3 训练） | N=6 (fail=0), P50=617.49 ms / P90=806.97 ms, RTF=0.34 | N=8 (fail=0), P50=1903.56 ms / P90=2216.19 ms, RTF=0.29 | N=5 (fail=0), P50=2280.38 ms / P90=2739.02 ms, RTF=0.25 | N=10 (fail=0), P50=1201.05 ms / P90=1280.65 ms, RTF=0.25（注：模型训练源自 AISHELL-3） |

## 2. 整句合成 vs 分段流水线首段先播对照（多字段确认 + 长 FAQ，N=13）

| 后端 | 整句首播就绪 P50/P90 (ms) | 分段首播就绪 P50/P90 (ms) | 计划内语义停顿均值 (ms) | 额外等待空档均值 (ms) | 欠载次数 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| tacotron2 | 7955.3 / 12194.49 | 2422.83 / 4572.98 | 603.077 | 699.38 | 11 |
| matcha_vocos | 3936.68 / 4566.65 | 920.63 / 1074.56 | 701.538 | 0.0 | 0 |
| vits_aishell3 | 2070.59 / 2342.73 | 442.96 / 520.02 | 701.538 | 0.0 | 0 |

## 3. 三种适老播报风格对照（多字段确认 N=8，客观声学 + Zipformer ASR 代理，非真人试听）

| 后端 | 播报风格 | 均值时长 (s) | 清晰频段能量比 (dB) | Zipformer 干净字段召回代理 | Zipformer 老人噪声信道代理 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| tacotron2 | default | 6.169 | -11.663 | 0.875 | 0.85 |
| tacotron2 | slow_uniform | 7.178 | -11.791 | 0.875 | 0.875 |
| tacotron2 | field_protected | 6.213 | -8.249 | 0.819 | 0.875 |
| matcha_vocos | default | 6.235 | -11.025 | 0.771 | 0.735 |
| matcha_vocos | slow_uniform | 6.839 | -10.89 | 0.802 | 0.802 |
| matcha_vocos | field_protected | 7.187 | -7.577 | 0.833 | 0.833 |
| vits_aishell3 | default | 5.204 | -12.923 | 0.408 | 0.315 |
| vits_aishell3 | slow_uniform | 5.7 | -12.93 | 0.385 | 0.344 |
| vits_aishell3 | field_protected | 6.137 | -9.804 | 0.383 | 0.094 |

对应原始 JSON 数据：`phase3_backend_benchmark_aarch64.json`
