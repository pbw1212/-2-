# C 模块 · 离线问答与多轮预问诊

## 第三阶段

### 先在电脑上体验

从仓库根目录启动。文本模式只需 Python 3.11 或更新版本，使用模拟播放回执。下面的数据库保存在本地，重启后仍可读取档案、偏好、预约和已确认的摘要。省略 `--db` 可使用一次性的内存库。

```powershell
python -B -m c_module.phase2 --phase3 --db integration/runtime/clinic-demo.sqlite chat
```

按行输入，试试以下三条路径。每说一句先等助手回答。菜单支持直接说需求，也可以说第一项到第四项。

| 目的 | 示例话术 |
| --- | --- |
| 预问诊后挂号 | 挂号登记 → 需要 → 我这两天牙有点疼 → 复诊去哪儿签到 → 不是两天是三天 → 没吃药 → 对 → 不同意 → 需要 → 明天下午 → 确认 |
| 复诊和偏好 | 我是王秀英 → 是我 → 记住以后周二不方便 → 复诊 → 直接预约 → 这次只有周二有空 → 可以 → 确认 |
| 连续查询和换人 | 用药查询 → 王秀英 → 是我 → 到了医院先上哪儿报到 → 换个人办理 → 刘志强 → 是我 → 用药查询 → 不用了 |

说“再说一遍”可重听，在填写过程中说“上一步”可重新填写；“取消”停止当前业务，“返回菜单”清掉未完成的草稿，“结束”退出本次会话。已保存的记录不受影响。确认挂号后可以直接说下一项需求。已完成身份确认时，后续业务沿用该身份，换人后重新核实。不要使用真实患者资料。

### 运行方式和边界

- `--phase3` 默认使用连续菜单。旧的单任务菜单用 `--phase3 --classic-menu`，无菜单入口用 `--phase3 --legacy-entry`。Python 嵌入调用传入 `DialogService(phase3=True, unified_services=True, continuous=True)`，未指定连续模式的旧调用保留原行为。
- 挂号时先问是否预问诊，科室明确可直接登记。未知科室时先收集、确认并保存摘要，单独询问共享意愿后再给出模拟候选。拒绝共享仍可挂号。对没有规则支持的主诉，例如“我的头有点痛”，可记录为“头痛”，由人工确认科室。当前只提供课程模拟流程。
- 已指定医生时按 [模拟选项](data/visit_options.json) 核对医生与科室、星期和时段。未指定医生时支持普通科室登记。偏好影响选项的筛选和排序。本次改时间不会改写长期偏好。模拟排班只包含星期，推荐日期取参考日之后下一个匹配日。
- 用药查询按确认的档案 ID 分开播报 [模拟处方](data/medications.json) 和最近一次确认的自述。查询参考日当天及之前的最近一份模拟处方。自定义档案时不自动套用内置处方，可用 `--medications` 提供相同结构的 JSON。首次就诊可口头同意新建本地模拟档案，不自动录入声纹。姓名和口头确认仅适用于课堂模拟。
- 一次唤醒对外保持同一个 `session_id`，每项业务内部独立保存。首项沿用原会话 ID，下一项使用新的 `task_id` 作为 SQLite 记录和 D 状态机的内部会话键。用 `service.latest_summary(session_id)` 找到本次会话当前用户最后保存的摘要，用该摘要的内部键查回执。医生端按 `summary_id` 和版本交接。
- B 的 `split_question` 和 `restate` 分别触发拆问或短句慢读。D 的声纹模板须提前准备，默认声纹配置要求有效语音至少 1200 ms，前两名分差小于 `min_margin`（默认 0.03，演示起点，需在本机标定）时保留歧义，转口头核实。独立流程咨询不先查档案。声音事件先核实本人归属，再根据回答记录是否为伴随不适。
- 麦克风连续模式默认运行上限 600 秒，结束会话后重新待机。可在 `mic` 后加 `--single-session` 让一次会话结束后退出，或加 `--seconds 300` 指定总时长。板端启动和医生端命令见下文。完整的设备演示须使用真实 TTS 后端。

### 12 月 13 日桌面验证

以下使用人工编写的诊断和回归样例，已用于发现问题和调整规则。结果不能估计真实老年人群的准确率。

| 检查 | 结果 |
| --- | --- |
| [60 句口语字段回放](results/oral_comparison.json) | 同一批文本，旧版 159c30c 完全匹配 10 句，改进后匹配 60 句，59 个目标字段全部匹配。用例含间隔词、否定、既往和他人描述。 |
| [Qwen2.5-0.5B](results/menu-qwen25.json) 和 [Qwen3.5-0.8B](results/menu-qwen35.json) | Windows 本机 llama-server，Q4_0、4 线程、上下文 2048。40 句菜单意图中规则判对 38 句，独立模型分别为 9 和 10 句，规则未确定时采用模型建议分别为 34 和 38 句。默认未启用模型。 |
| 模型独立抽取 | 60 句上两款模型均未正确写入目标字段。前者有 58 句输出被证据校验拒绝、2 句无效，后者只在预期为空的 10 句上完全匹配。此项单独评测模型，并未把规则的结果算给模型。 |
| [15 轮 WAV 回放](results/clinic_audio_replay.json) | Windows 离线合成输入，真实 Zipformer，B 能量语流、D 默认检测配置，无注册模板，模拟合成和播放输出。唤醒后 15 次开麦、15 条最终转写。B 和 D 各 15 轮按时返回，未验证真人声纹命中。 |

复跑命令如下。模型评测需先按下文启动本地服务，再给 `evaluate_clinic` 加 `--port 8080`，或给 `evaluate_previsit` 加 `--model qwen 8080`。可用 `--out` 保存逐条结果。

```powershell
python -B -m c_module.evaluate_clinic
python -B -m c_module.evaluate_previsit --data c_module/data/oral_eval.json
python -B -m c_module.evaluate_dialog_history
python -B -m c_module.evaluate_phase3
python -B -m unittest discover -s c_module/tests -q
```

Windows 安装好两种中文音色、A/E 依赖和本地识别模型后，可复跑语音样例。每次用新目录保留日志，音频按下面的顺序回放。第 3 轮为“我的头有点痛”，第 6 轮改为四天，第 9 轮拒绝共享，第 10 轮由用户自行指定科室。日志含模拟对话原文，请保存在本地。

```powershell
$run = "integration/runtime/clinic-" + [guid]::NewGuid().ToString("N")
powershell.exe -NoProfile -File c_module/synthesize_faq_audio.ps1 -Cases c_module/data/clinic_audio.json -OutputDir "$run/wav"
$turns = 1,2,3,4,6,7,5,8,9,10,11,12,13,14,15 | ForEach-Object { "$run/wav/c$_.wav" }
python -B -m integration.stage2 --phase3 --reference-date 2026-12-13 --work-dir $run --log "$run/replay.jsonl" wav --wake-wav "$run/wav/c0.wav" @turns
python -B -m c_module.evaluate_clinic --log "$run/replay.jsonl"
```

### 统一服务入口

使用 `--phase3` 时，唤醒后先播完四项服务菜单，再开始识别第一轮。可以直接问「去哪儿签到」，也可以说「用药咨询」「继续上次复诊」「开始预问诊」或「我想挂骨科」。当前服务内的短答沿用该服务的上下文。「我是来看病的」会追问是继续上次复诊还是这次挂号。

- **流程咨询**。按本地 FAQ 检索。高分且领先明显时读库内答案，有短版时优先用短版。分差较小时模型只可选择候选条目和已有话术。模型超时、放弃或库外问题走澄清或人工咨询。
- **查用药记录**。姓名或声纹候选需经本人确认后才查询，分别说明模拟处方与自述记录。涉及本次如何用药，由医生或药师答复。
- **继续上次复诊**。确认本人后读取上次医生与摘要，询问这次的变化。明确说「症状和上次一样」可沿用曾确认的症状，本次持续时间与用药重新核对。
- **预问诊或挂号**。已选科室直接走登记。科室未知时先记录主要不适等信息，再按 `data/triage_rules.json` 给出模拟科室候选。用户选择后继续填写并确认预约。无法覆盖的情况引导人工导诊。可用 `--triage-rules` 更换模拟规则。实际导诊需使用医院审核的规则。 [门诊人工分诊示例](https://qsy.jinan.gov.cn/colqsy11500/art/2025/art_qsy11500_qsy70698.html)

启动本地 `llama-server` 后，将端口传给 `--service-model-port`。只在无法用规则确定服务或 FAQ 候选接近时调用。可用 `--service-model-timeout` 调整等待时间。离线模型服务未配置、未启动或超时时，菜单和各项服务仍可用。旧版无需菜单的启动方式为 `--phase3 --legacy-entry`。

```bash
python -B -m integration.stage2 --phase3 --service-model-port 8080 \
  --work-dir integration/runtime/services --log services.jsonl wav turn1.wav turn2.wav
```

### 档案、旁路和患者授权

第三阶段通过 `--phase3` 启用，沿用第二阶段的 FAQ、改口和确认流程。可以口头说「我是王秀英」或「使用档案」。D 的匹配结果只用于提出候选。患者确认后才能读取该档案的上次医生、用药或摘要。「退出档案」可转回匿名。持续换人时从新档案重新开始草稿。

用「记住以后周二不方便，最好是李医生」保存偏好，用「查看我的偏好」「修改偏好，以后最好周四」「清除医生偏好」查询和更新。用「推荐康复科复诊选项」查看过滤和排序后的模拟选项。临时说「这次只有周二有空」覆盖本次选择里的星期限制。可用 `--without-profiles` 对照匿名流程。配置用 `--profiles` 和 `--visit-options` 指定，默认复用已有模拟档案和本模块的 `data/visit_options.json`。

确认复述后先保存摘要，再单独询问是否允许医生查看。只有患者同意才共享对应版本。授权前修改会重新复述和询问，使用本次成功播放的回复 ID。若只同意保存，医生端不会显示摘要字段。

```powershell
python -B -m c_module.phase2 --phase3 --reference-date 2026-12-09 demo --inject-playback-failure
python -B -m c_module.evaluate_phase3 --out ./phase3-comparison.json
python -B -m unittest discover -s c_module/tests -v
```

整机运行时，A 给 B、D 提供本轮临时音频。B 的语流提示可拆开用药问句或缩短重述。D 报告的咳嗽、清嗓需要患者确认归属才会进入摘要。默认等待旁路至多 150 毫秒，模型异常、超时或迟到时继续本轮。运行日志用 `side_channel` 记录结果与等待时间，音频引用由总装回收。

```bash
python -B -m integration.stage2 --phase3 --work-dir integration/runtime/phase3 \
  --tts matcha_vocos --require-audio --log phase3-board.jsonl mic --rate 16000 --channels 1
python -B -m e_module.doctor_summary_app --db integration/runtime/phase3/handoff.sqlite3
```

可用 `wav` 子命令复放同规格的录音，默认用模拟播放器。按设备配置播放与采集参数。用 D 的 `speaker-init` 在本机注册模拟声纹，再把模板路径交给 `--speaker-templates`。没有模板时仍可口头验证身份。B 的情感后端用 `--b-emotion` 选择，权重和配置由 `--b-flow-config` 预先指向本地。D 的 CAM++ 与 YAMNet 可用 `--speaker-config` 与 `--acoustic-config` 切换。第三阶段入口根据患者本轮回答授权交接，启动参数无需预先授予共享。

### 第三阶段验收

双档案用相同的模拟话术对照。启用档案时两案合计补问 2 次，关闭时为 4 次。两案都验证了本轮明确要求覆盖旧偏好，且各自的用药来源正确。逐轮结果见 [双用户档案对照](results/phase3_profile_comparison.json)。

```text
python -B -m pytest c_module/tests integration/tests -q
python -B -m c_module.evaluate_phase3 --out phase3-profile-comparison.json
```

板端使用 `--phase3` 并为每次实录指定独立日志。检查唤醒菜单的成功回执早于首轮开麦，确认身份前没有播报历史记录，用户同意之前医生端没有可见摘要，授权后页面显示与 C 相同的摘要编号和版本。树莓派断网下的 A–E 最终整机记录及两款 Q4_0 小模型的同口径板端对照待实机补齐。

## 第二阶段

整机入口接收 A 的 `ASR_FINAL` 和 E 的 `PLAYBACK_RESULT`，返回协议 v1 的 `REPLY_REQUEST` 和 `TURN_CONTEXT`。流程问答沿用本地 FAQ，预问诊支持补问、插问接回、局部更正、复述确认、取消和 SQLite 保存。模拟预约复用 `d_module/02_D源代码` 的多轮状态机和登记库。阶段二演示使用模拟信息和匿名会话。

从仓库根目录运行，建议使用 Python 3.11 或更新版本。内置分词和规则模式只使用标准库。

```powershell
python -B -m c_module.phase2 --reference-date 2026-11-24 demo --inject-playback-failure
python -B -m c_module.phase2 --reference-date 2026-11-24 --db ./c-demo.sqlite demo
python -B -m unittest discover -s c_module/tests -v
```

演示输入为脚本化文本，播放回执也是模拟生成。最后一行 `saved_summary` 可查到主诉“咳嗽”、修正后的持续时间“三天”和未确认药名。数据库和日志应写到本地运行目录，提交前检查是否包含自录原话。

### 接入 A 与 E

- Python 内嵌入口为 `c_module.dialog.DialogService`。唤醒后调用 `start_session(session_id)`，向 E 送首轮 `TURN_CONTEXT`。总装应给每次唤醒分配新会话 ID，并串行调用 `handle(event)`。
- A 在收到 E 的 `LISTEN_START` 后开始本轮，预问诊字段可走 A 的 `general` 热词上下文。C 发回复，收到同会话、同轮、同回复 ID 的成功回执才发下一轮上下文。失败时本轮换新回复 ID 重试。总装可用 `is_closed(session_id)` 判断终止。
- 只有当前已播完的草稿版本和指定确认轮同时匹配，才会提交摘要。同一会话的重复确认复用一次写入。保存失败会保留草稿，再次复述后等待确认。
- `python -B -m c_module.phase2 serve` 提供 UTF-8 JSONL 入口。先发 `{"op":"start_session","session_id":"local-demo-1"}`，再发协议事件。用 `python -B -m c_module.phase2 replay-asr 日志.jsonl` 可回放 A 的原始 `final` 或统一 `ASR_FINAL` 记录，播放回执仍使用模拟。

### 使用新版 A 的整机入口

`integration.stage2` 接入提交 `adaaa05` 的 `Stage2A`。A 处理唤醒、判停与转写，C 决定下一步业务动作，E 完成本轮回执后才向 A 放行下一轮。B、D 旁路线索留给全组联调。已有 `python -m integration` 仍可回放原登记流程。

```bash
python -m pip install -r a_module/requirements-stage2.txt -r c_module/requirements.txt scipy pypinyin
python a_module/fetch_models.py --stage2
python -B -m integration.stage2 --log stage2-wav.jsonl wav faq.wav symptoms.wav followup.wav
python -B -m integration.stage2 --endpoint-config ./b_module/config/endpoint.json --tts real --require-audio --log stage2-pi.jsonl mic --rate 16000 --channels 1
python -B -m pytest integration/tests/test_stage2_previsit.py -q
```

WAV 模式每轮一个同采样率、同声道数的文件。可加 `--wake-wav` 使用同格式的唤醒录音，默认用模拟合成和播放器。麦克风模式依赖实际声卡，阵列模式填写实测采样率、声道和 `--array`。真实合成需提前按 E 的说明准备 Tacotron2 权重。

整机入口的 `--endpoint-config` 接收与 A 独立入口相同的 JSON。将实际板端配置路径放在 `wav` 或 `mic` 子命令之前。复现 A 的长停顿回放可复制 `b_module/config/endpoint.json`，把 `strategies.adaptive_question.open` 和 `limits.max_wait_ms` 设为 2300。现场阈值按设备录音标定，日志的 `run.endpoint_config` 记录本次使用的配置路径。

在 Windows 上，已用 A 的真实 Zipformer 对离线合成 WAV 完成唤醒和六轮判停。第五轮复述为“咳嗽、三天、没有吃药”，第六轮确认后库内只有一份摘要。C 从实际转写“复诊迁到去哪里”纠正了限定场景下的签到问法，也验证了“等会儿去哪儿签到”答复后继续用药补问。E 在这次回放中使用真实门控服务及模拟合成、模拟播放器。真实板载麦克风与扬声器的联调留待树莓派验收。

同一段长停顿 WAV 在默认配置下转写为“我想约康复科”，C 继续追问日期。通过整机入口加载 2300 ms 的演示配置后，转写保留“下周四下午”，C 复述预约信息，第二轮识别“对”后保存模拟预约。

### 规则和小模型对照

18 条自编诊断用例包含短答、改口、明确否认、药名不详、跳过和无关话语。用 `--out` 保存逐条预测和指标。两款小模型通过 `--model 标签 端口` 逐个运行。端口只连接 `127.0.0.1`。模型回答须通过 JSON 形状和原话证据校验。主链默认使用规则，显式用 `--model-port` 开启后，模型只补规则无法识别的当前追问字段。

```bash
python3 -B -m c_module.evaluate_previsit --out rules.json
llama-server -m /path/to/model-Q4_0.gguf --alias previsit --host 127.0.0.1 --port 8080 \
  --offline --reasoning off -ngl 0 -c 2048 -t 4 -np 1
python3 -B -m c_module.evaluate_previsit --model qwen2.5-0.5b 8080 --out qwen25.json
# Stop the first server, start Qwen3.5 with the same options, and then run:
python3 -B -m c_module.evaluate_previsit --model qwen3.5-0.8b 8080 --out qwen35.json
```

板端两个模型各用 Q4_0，固定线程、上下文长度、输出预算和测试集。记录 GGUF 文件校验值、llama.cpp 版本及板型。脚本记录探活后的请求延迟、有效格式数、无依据字段和超时。冷启动和进程峰值内存另从设备采集。权重需要预先放到板端本地路径。[llama.cpp 服务端说明](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) · [Qwen2.5-0.5B Q4_0 文件](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/blob/main/qwen2.5-0.5b-instruct-q4_0.gguf) · [llama.cpp 维护方的 Qwen3.5-0.8B GGUF](https://huggingface.co/ggml-org/Qwen3.5-0.8B-GGUF/tree/main)

### 可选意图辅助

在当前预问诊追问为持续时间或用药，且本轮同时具有回答线索和疑问表达时，可请本地小模型区分 FAQ、预问诊回答与需要澄清。已明确的回答和流程插问直接由规则处理。建议的标签只影响这一步分流，字段仍由现有提取与保存流程处理。

`--intent-model-port` 与字段兜底的 `--model-port` 分别配置，也可以指向同一个本地 llama.cpp 服务。仅传端口默认使用 `shadow`，记录建议并沿用规则结果。显式使用 `--intent-mode assist` 时，歧义轮才会采用通过校验的建议。超时、服务不可用或格式错误时按规则继续。

```powershell
python -B -m c_module.phase2 --intent-model-port 8080 replay-asr ./asr.jsonl
python -B -m integration.stage2 --intent-model-port 8080 --intent-mode assist --log ./stage2-intent.jsonl wav ./symptoms.wav ./ambiguous-reply.wav
```

独立入口将意图诊断写到标准错误。整机入口将 `intent_decision` 记录和本轮协议事件一起输出。诊断包含会话、轮次、期望字段、规则意图、模型建议和选用意图。

[意图路由实验记录](intent_routing_experiment.md)包含独立分类试测、冲突触发对照和实际 ASR 转写复测。

### 当前验收记录

| 验收项 | 当前数据 |
| --- | --- |
| 规则字段基线 | 本机运行 18 条诊断样本，16 条完全匹配，21 个目标字段识别正确 18 个。两类失误是未覆盖的口语表达及较长的记不清表达。 |
| C 和原登记回归 | C 新增 9 项测试通过，覆盖保存失败、迟到回执和重复确认。原登记 14 项测试通过。 |
| A 输出回放 | 回放 `a_module/验证/热词对照.json` 的 `test_01`。使用已归档的 Zipformer 对合成语音的实际转写。C 生成神经内科、12 月 1 日上午的复述。 |
| C 与 E 软件联调 | 六轮文本驱动 E 状态机。使用测试合成器和模拟播放器，注入一次播放失败并复测开麦，最后保存最新版摘要一次。 |
| 本机小模型 | Windows CPU、llama.cpp b12774、四线程、2048 上下文、Q4_0、同一批 18 条自编用例。Qwen2.5-0.5B 完全匹配 2/18、正确字段 2/21，P50 约 843 ms，P90 约 1041 ms。Qwen3.5-0.8B 全部返回空字段，完全匹配的 2 条是预期为空的样本，正确字段 0/21，P50 约 616 ms，P90 约 684 ms。规则继续作为默认路径。 |
| 树莓派实机 | 断网启动、真实播报、录音链路和两款模型的板端时延待验收。 |

## 第一阶段 · 独立文本理解基线

在电脑上用模拟事件验证文本流程。A 的 `ASR_FINAL` 提供最终转写，D 的 `TURN_CONTEXT` 提供当前问题和参考日期。C 返回 `NLU_RESULT`，交给 D 决定接下来怎么回应。

## 在 PowerShell 回放

在本仓库根目录运行以下命令。这个基线只用 Python 3.7 及以上版本的标准库，现有 Python 可直接使用。

```powershell
$env:PYTHONUTF8 = '1'
python -B -m c_module
```

程序逐行输出 JSON。每行包含输入事件、返回事件和 `passed`，FAQ 用例另有候选和分数。用下面三条命令单独演示咨询、预约和改口。

```powershell
python -B -m c_module --case faq
python -B -m c_module --case book
python -B -m c_module --case correct
```

也可以手工测试一句话。回放使用固定参考日期 `2026-11-24`。手工测试可以用 `--reference-date` 指定其他日期。

```powershell
python -B -m c_module --text '下午' --phase collecting --expect period
python -B -m c_module --text '改成周五吧' --phase collecting --reference-date 2026-11-24
```

保存完整回放日志时，先创建 `tmp` 目录，再运行 `python -B -m c_module | Set-Content -Encoding utf8 .\tmp\c_phase1_replay.jsonl`。

## 交给 D 的内容

| 文本 | 关键输出 |
| --- | --- |
| 复诊要带什么？ | `intent=faq`，`faq_id=bring_documents`，附模拟标准答案 |
| 我想约康复科，下周四下午。 | `intent=book`，科室为 `rehab`，日期为 `2026-12-03`，时段为 `afternoon` |
| 改成下周五吧。 | `intent=correct`，只返回 `date=2026-12-04` |
| 改成周五吧。 | `intent=correct`，日期待澄清，候选为 `2026-11-27` 和 `2026-12-04` |
| 下午。 | D 问时段时，`intent=provide_slot`，时段为 `afternoon` |
| 取消这次登记。 | `intent=cancel` |

Python 调用入口为 `from c_module.nlu import CModule`。启动时构造一次 `CModule()`，每轮调用 `module.process(asr_final, turn_context)`。两个输入都是事件字典，`turn_context` 可省略。联调方负责将当前轮的事件送入 C。C 只采用与转写的 `session_id` 和 `turn_id` 都相符的上下文。

## 数据与测试清单

- `data/faq.json` 有 26 条模拟流程 FAQ。每条包含标准问、口语变体、标准答和来源。索引按问法打分，同一条 FAQ 取最高分。
- `data/slots.json` 是模拟科室、医生和时段的别名表。科室和医生 ID 需与 D 的模拟档案核对。
- `data/replay.json` 是第一阶段的测试清单。每条样例记录转写、所需上下文和预期结果，可直接增加样例。正式评测应另留未用于编写规则和调阈值的问法。

问答基线按课程的分词、TF-IDF、相似度排序流程实现，使用内置词表，初始拒答阈值为 0.30，前两条不同 FAQ 的最小分差为 0.06。相对日期按会话参考日解析。只说“周五”时，给出最近一次周五与再下一周的周五供澄清。

## TF-IDF 与 BM25 对照

默认使用 TF-IDF。加入 `--retriever bm25` 即可用 BM25 回放，意图、槽位和事件格式沿用现有接口。联调时也可以构造 `CModule(retriever="bm25")`。

```powershell
python -B -m c_module --retriever bm25 --case faq
python -B -m c_module.evaluate_faq
python -B -m c_module.evaluate_faq --details
```

两种方法共享分词和问答库。评测用 18 条自编开发问句选阈值，用 32 条留出问句比较首选命中、实际作答和库外拒答。[实验口径和结果](faq_comparison.md)

## Jieba 分词对照

加上 `--segmenter jieba` 可使用 Jieba 搜索模式，加载与内置分词相同的业务词表。TF-IDF 和 BM25 均可选，两种算法分别使用针对 Jieba 校准的阈值。默认入口沿用内置分词。

```powershell
python -m pip install -r c_module/requirements.txt
python -B -m c_module --segmenter jieba --retriever tfidf --case faq
python -B -m c_module.evaluate_faq --segmenter both --details
```

代码联调时可用 `CModule(segmenter="jieba", retriever="tfidf")`。使用内置分词的运行入口只依赖 Python 标准库。

## 阶段二 FAQ 检索对照

三种文本表示各搭配 TF-IDF 余弦和 BM25。Jieba 沿用现有业务词表和低权重字符二元组，纯字符方案使用单字和相邻双字，PKUSEG 使用医药模型的分词结果。另有字符归一化编辑距离，以及开发集胜出的文字方案叠加带声调的拼音音节匹配。拼音使用加权倒数排名融合，文字排序权重较高。

启动前先安装可选依赖，并把 [PKUSEG 官方医药模型](https://github.com/lancopku/pkuseg-python/releases/tag/v0.0.16) 的 `medicine.zip` 解压到本地。将含 `features.pkl` 和 `weights.npz` 的目录传给 `--pkuseg-model`。运行时从本地加载模型。

```powershell
python -m pip install -r c_module/requirements.txt "spacy-pkuseg==1.0.2" "pypinyin>=0.49.0"
python -B -m c_module --segmenter char --retriever tfidf --case faq
python -B -m c_module --segmenter char --retriever bm25 --pinyin-assist --case faq
python -B -m c_module --segmenter pkuseg --pkuseg-model ./models/pkuseg-medicine --case faq
python -B -m c_module --retriever edit --case faq
```

第二阶段对话入口 `c_module.phase2` 和整机入口 `integration.stage2` 也支持这些参数，放在 `demo`、`serve`、`wav` 或 `mic` 等子命令前。新方法的运行阈值暂用于功能验证，默认运行方案仍为内置分词加 TF-IDF。

```powershell
python -B -m c_module.evaluate_faq --segmenter stage2 --plan
python -B -m c_module.evaluate_faq --segmenter stage2 --pkuseg-model ./models/pkuseg-medicine --data ./faq_eval.json --details
```

`--plan` 只列对照项。正式对照用同一问答库，以开发集校准阈值并选出拼音融合的文字基线，再用留出集统计首选命中、正确作答、误答和库外拒答。可用 `--data` 指定与 [现有样例](data/faq_eval.json) 同结构的 JSON。对照入口直接将问句交给检索器，跳过业务 NLU 的专项同音纠错规则。

## 对话历史与 FAQ 复测

[复测报告](retest_report.md) 汇总对话历史对照、口语 FAQ 与 ASR 转写结果，附数据、逐题结果和复跑命令。

## 课程原版问答

课程原版 `QA_base` 的运行命令、四条样例结果和 Gensim 参数核查见[课程问答基线复现](course_baseline/README.md)。
