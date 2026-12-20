# -*- coding: utf-8 -*-
"""d_module/02_D源代码/dmodule：兼容入口，实际实现位于 d_module_3/01_代码/dmodule。"""
from pathlib import Path

_TARGET = Path(__file__).resolve().parents[3] / 'd_module_3' / '01_代码' / 'dmodule'
if str(_TARGET) not in __path__:
    __path__.append(str(_TARGET))
