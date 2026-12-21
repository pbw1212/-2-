# C 模块实验结果与复现索引

C 负责把 A 的转写转为可确认的业务记录，结合 B 的语流提示和 D 的声纹候选、声音事件调整追问，再通过 E 播放回执和医生端完成交接。挂号、复诊、问流程和查用药可在同一会话内切换。预约、处方和导诊均使用模拟数据。

**建议报告重点写两项对照**。同一句简短回答能否被正确写入，取决于系统是否保留了上一轮问题。20 条上下文样例中，只看末句完全匹配 7 条，带历史匹配 20 条，另外 25 个无需改动的既有字段全部保留。两份模拟档案的对照中，补问合计从 4 次降至 2 次，重复提问从 2 次降至 0 次。样本量很小，结果只说明特定流程的行为。

## 最终桌面复测

组内 main 基线为 `096c8a6`，本次改动限于 C 目录。以下是 Windows 11、Python 3.13.9 的本机结果。自编样例参与过开发和规则调整，不能用来估计真实老年人群的准确率。

| 实验 | 结果与口径 | 数据和记录 |
| --- | --- | --- |
| 基础事件 | 17/17 个模拟输入符合预期，包含识别失败 | [汇总](results/final-regression.json) |
| 预问诊字段 | 18/18 句完全匹配，21/21 个目标字段正确。整句匹配要求没有漏填和多填 | [输入](data/previsit_eval.json) · [逐句结果](results/final-previsit.json) |
| 口语表达 | “我的头有点痛”等 60 句完全匹配，59/59 个目标字段正确。部分句子应当不写入任何字段。旧版 `159c30c` 仅匹配 10/60 句 | [输入](data/oral_eval.json) · [旧版对照](results/oral_comparison.json) · [复测](results/final-regression.json) |
| 对话历史 | 只看末句 7/20，带历史 20/20，非目标字段保留 25/25。与修复后逐条记录一致 | [修复前](results/dialog_history.json) · [修复后](results/dialog_history_after_fix.json) |
| 档案与偏好 | 两例开启档案后均按偏好改变选项，本轮明确要求均能覆盖长期偏好。两组用药及来源各正确 2/2 | [逐轮记录](results/phase3_profile_comparison.json) · [复测](results/final-regression.json) |
| 连续对话 | 同一组合成 WAV 分别用基础和增强配置回放。每次唤醒一次，15 次开麦、15 条最终转写，B 和 D 各 15 次按时返回。两次均通过六项检查 | [台词](data/clinic_audio.json) · [两组回放](results/final-audio.json) |

音频回放使用 A 的真实 Zipformer 和 B 的能量语流分析。D 基础配置使用频谱与启发式检测，增强配置加载 CAM++ 和 YAMNet。两组均不注册用户模板，未启用 B 情绪模型。E 使用真实回执逻辑、模拟合成与播放。检查涉及轮次、旁路、头痛改为四天且否认用药、流程咨询后续办、拒绝共享和骨科登记。**15/15 是轮次完成数**，不能据此推断字错率、声纹准确率或现场时延。

[桌面联调测试](desktop/test_desktop.py) 通过本机 HTTP 验证医生端可见性。只确认保存或只说“同”时不显示摘要字段，明确同意后才显示当前摘要。新任务需要独立授权，重开会话后医生端不再自动展示旧记录。另测了候选并列和连续任务的回执与交接。

## 规则与模型

[菜单样例](data/service_eval.json) 有挂号/预问诊、复诊、流程咨询、用药、澄清五类，每类 8 句。CPU 本地 llama.cpp b12774，Q4_0，4 线程，上下文 2048。表内数字均为 40 句中判对的句数。复测文件含模型校验值和逐句结果。

| 版本与模型 | 仅规则 | 仅模型 | 组合 | 进入回退的样例数 |
| --- | ---: | ---: | ---: | ---: |
| [12 月 13 日 Qwen2.5-0.5B](results/menu-qwen25.json) | 38 | 9 | 34 | 8 |
| [12 月 13 日 Qwen3.5-0.8B](results/menu-qwen35.json) | 38 | 10 | 38 | 8 |
| [最终 Qwen2.5-0.5B](results/final-menu-qwen25.json) | 40 | 9 | 40 | 1 |
| [最终 Qwen3.5-0.8B](results/final-menu-qwen35.json) | 40 | 10 | 40 | 1 |

最终组合没有超过规则。默认保留规则，模型辅助需显式开启。两次复测沿用开发样例，不能把差异归因于模型能力提升。

- [预问诊字段历史实验](results/field-history.json) 补录了此前保存在本地的 Windows CPU 结果。第二阶段规则整句匹配 16/18，目标字段正确 18/21。Qwen2.5 和 Qwen3.5 均为 2/18，目标字段分别正确 2/21、0/21。请求耗时中位数约为 843 和 616 毫秒，不含模型启动。中间版本规则为 17/18，最终规则为 18/18。字段抽取和菜单分类使用不同任务与评分标准。
- [早期意图辅助实验](intent_routing_experiment.md) 和 [逐题记录](results/intent_routing.json) 使用另 32 条话术。规则与辅助方案在原文上分别判对 15、20 条，无噪转写 16、21 条，加噪转写 16、20 条。每组均有 1 条原本正确却改错。另测 12 条 SeniorTalk 闲聊，均未触发模型。不要和上表合并计分。

## FAQ 检索与语音误差

[当前库](data/faq.json) 有 26 条模拟问答。[评测集](data/faq_eval.json) 用 18 句开发数据选阈值，32 句测试数据包含库内 24 句和库外 8 句。下表取 [最终记录](results/final-regression.json) 中的 `faq → 分词方法 → 检索方法 → test`，不混用 `default_test`。首选正确只看库内排序，实际作答还要通过分数与分差阈值。误答含错误接收的库外问题。

| 分词与检索 | 库内首选正确 / 24 | 实际作答 / 32 | 答对 | 误答 | 库外拒答 / 8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 内置 TF-IDF | 17 | 20 | 12 | 8 | 5 |
| 内置 BM25 | 18 | 20 | 15 | 5 | 6 |
| Jieba TF-IDF | 18 | 16 | 12 | 4 | 6 |
| Jieba BM25 | 18 | 24 | 17 | 7 | 5 |

Jieba BM25 答对最多，同时误答 7 句。内置 BM25 少答对 2 句，也少误答 2 句。早期 [12 条 FAQ 的检索实验](faq_comparison.md) 使用较小的知识库。另一次 [36 句口语与 ASR 复测](retest_report.md) 中，无噪字错率为 19/659（2.88%），8 dB 白噪声下为 57/659（8.65%）。[逐题记录](results/faq_retest.json) 可供核对。

## 如何复跑

从完整仓库根目录运行。文本评测的可选分词依赖见 [requirements.txt](requirements.txt)。跨模块测试需按各模块说明装好依赖，D 在自己的代码目录单独运行。音频、模型服务和双页面的操作步骤见 [README](README.md)。

```powershell
python -B -m c_module
python -B -m c_module.evaluate_previsit
python -B -m c_module.evaluate_previsit --data c_module/data/oral_eval.json
python -B -m c_module.evaluate_dialog_history
python -B -m c_module.evaluate_phase3
python -B -m c_module.evaluate_faq --segmenter both
python -B -m c_module.evaluate_clinic
python -B -m pytest -q -rs a_module/tests b_module/tests c_module/tests c_module/desktop/test_desktop.py integration/tests e_module/tests
Push-Location d_module_3/01_代码
python -B -m pytest -q tests
Pop-Location
```

本机自动测试共通过 422 项，失败 0 项，跳过 7 项。A 16、B 244、C 75（含 3 项桌面联调）、D 26、E 45、共享集成 16。跳过项为 B 的 Silero VAD 和两项未开启的情绪模型测试、共享集成指定路径下缺少 Qwen 权重的一项测试、E 的三项可选语音模型测试。上面的 Qwen 路由评测使用独立本机服务。

提交包含业务代码、测试、评测、模拟输入和结果。`synthesize_faq_audio.ps1` 为 ASR 测试生成输入音频。模型权重、个人声纹、运行库、会话日志、原始音频、绘图和报告排版脚本均不随 C 模块提交。
