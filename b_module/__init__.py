"""B 模块：自适应语音端点检测（阶段一）+ 语流与语音情感（阶段二三）。

阶段一（S1–S15，已完成）：端点判停、对照实验、汇报材料。
阶段二、三（进行中）：端点判停已移交 A，本模块改为提供语流与情感线索给 C。

    python -m b_module manifest / annotate / replay / scan   # 阶段一工具
    python -m b_module.tools.smoke_models                    # 阶段二三环境自检
"""

__version__ = "0.2.0"
STAGE = "phase2-t1-t3"
