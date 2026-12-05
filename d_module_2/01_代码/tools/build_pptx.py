# -*- coding: utf-8 -*-
"""生成第二阶段 4 页正式汇报 PPTX（全部使用当前实验产物）。"""
from __future__ import annotations

import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(BASE, "..", "04_汇报材料", "图")
OUT = os.path.join(BASE, "..", "04_汇报材料", "D模块第二阶段汇报.pptx")

NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2F, 0x6F, 0xD0)
ORANGE = RGBColor(0xC7, 0x7C, 0x0A)
GRAY = RGBColor(0x55, 0x55, 0x55)
LIGHT = RGBColor(0xF2, 0xF5, 0xFA)
FONT = "微软雅黑"


def add_text(slide, x, y, w, h, lines, size=14, color=GRAY, bold=False, align=PP_ALIGN.LEFT):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    for i, text in enumerate(lines):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(6)
        run = paragraph.add_run()
        run.text = text
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.bold = bold
        run.font.name = FONT
    return box


def add_title(slide, title, subtitle=None):
    add_text(slide, 0.55, 0.3, 12.2, 0.7, [title], size=26, color=NAVY, bold=True)
    if subtitle:
        add_text(slide, 0.57, 0.98, 12.2, 0.45, [subtitle], size=12.5, color=GRAY)


def add_picture_fit(slide, name, x, y, w, h):
    path = os.path.join(FIG, name)
    with Image.open(path) as image:
        iw, ih = image.size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    slide.shapes.add_picture(path, Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                             Inches(pw), Inches(ph))


def add_badge(slide, x, y, w, h, label, value, note, color=BLUE):
    shape = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid(); shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = RGBColor(0xD5, 0xDD, 0xE8)
    add_text(slide, x + 0.12, y + 0.08, w - 0.24, 0.3, [label], size=10.5, color=GRAY)
    add_text(slide, x + 0.12, y + 0.32, w - 0.24, 0.45, [value], size=20, color=color, bold=True)
    add_text(slide, x + 0.12, y + h - 0.36, w - 0.24, 0.32, [note], size=8.5, color=GRAY)


def add_footer(slide, index, note):
    add_text(slide, 0.55, 7.05, 10.8, 0.3, [note], size=8.5, color=RGBColor(0x88, 0x88, 0x88))
    add_text(slide, 12.35, 7.05, 0.5, 0.3, ["%d / 4" % index], size=9, color=RGBColor(0x88, 0x88, 0x88))


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # P1
    slide = prs.slides.add_slide(blank)
    add_title(slide, "D 模块：面向老年复诊的声纹识别与声音事件检测",
              "双支路离线推理——判断“这次是谁在说”和“这一轮有没有咳嗽、清嗓”")
    add_text(slide, 0.6, 1.65, 4.5, 3.6, [
        "应用需求",
        "老年患者复诊时，系统需要先确认档案，再判断咳嗽、清嗓等症状线索。",
        "D 的两条支路",
        "声纹：CAM++ 把声音映射为 192 维向量，给出档案候选并拒识陌生人。",
        "事件：YAMNet 识别咳嗽、清嗓，输出起止时间窗。",
        "交给 C",
        "D 只给候选和事件，由 C 向患者确认后再使用档案或追问症状。",
    ], size=13, color=GRAY)
    add_picture_fit(slide, "图1_技术路线.png", 5.15, 1.55, 7.7, 4.9)
    add_footer(slide, 1, "数据：SeniorTalk（真实老年语音）、VocalSound（真实咳嗽/清嗓），均为桌面端离线实验")

    # P2
    slide = prs.slides.add_slide(blank)
    add_title(slide, "声纹识别：从 MFCC 基线到 CAM++",
              "SeniorTalk：19 位 75–85 岁老人；10 位登记（3 条登记 + 3 条测试），4 位陌生人，5 位开发选阈值")
    add_picture_fit(slide, "图2_声纹流程.png", 0.45, 1.5, 7.4, 2.35)
    add_badge(slide, 8.1, 1.55, 2.3, 1.05, "EER", "0.000", "CAM++（261 对试对）", BLUE)
    add_badge(slide, 10.55, 1.55, 2.3, 1.05, "EER", "0.104", "MFCC 基线", ORANGE)
    add_badge(slide, 8.1, 2.75, 2.3, 1.05, "陌生人误接受", "0 条", "CAM++；MFCC 为 4 条", BLUE)
    add_badge(slide, 10.55, 2.75, 2.3, 1.05, "同人相似度", "0.789", "三段模板；单段 0.750", ORANGE)
    add_picture_fit(slide, "图3_声纹对照.png", 0.45, 4.05, 5.3, 2.8)
    add_picture_fit(slide, "图_声纹相似度分布.png", 5.95, 4.0, 6.9, 2.9)
    add_footer(slide, 2, "口径：阈值只在开发集上选；测试集重新登记、只评测一次；有声不足 1.2 s 判 too_short（6/35）")

    # P3
    slide = prs.slides.add_slide(blank)
    add_title(slide, "声音事件检测：规则基线 vs YAMNet",
              "VocalSound 测试 200 条 + SeniorTalk 正常语音 32 条：咳嗽 50、清嗓 50、其他 100、语音 32")
    add_picture_fit(slide, "图4_事件流程.png", 0.45, 1.5, 7.4, 2.3)
    add_badge(slide, 8.1, 1.55, 2.3, 1.0, "咳嗽 F1", "0.727", "规则 0.491 → 校准 0.727", BLUE)
    add_badge(slide, 10.55, 1.55, 2.3, 1.0, "清嗓 F1", "0.460", "规则 0.247；仍是短板", ORANGE)
    add_badge(slide, 8.1, 2.7, 2.3, 1.0, "四类准确率", "0.772", "规则 0.582 / 固定 0.716", BLUE)
    add_badge(slide, 10.55, 2.7, 2.3, 1.0, "单条耗时", "43 ms", "规则 28 ms（桌面端）", ORANGE)
    add_picture_fit(slide, "图5_事件对照.png", 0.45, 4.0, 5.6, 2.85)
    add_picture_fit(slide, "图6_混淆矩阵.png", 6.3, 3.95, 6.5, 2.95)
    add_footer(slide, 3, "阈值由开发集分类别校准：咳嗽 0.91、清嗓 0.33；YAMNet 类别索引 Cough=42、Throat clearing=43")

    # P4
    slide = prs.slides.add_slide(blank)
    add_title(slide, "连续事件检测优化与实验结论",
              "真实片段拼接 6 条（约 79 秒）：SeniorTalk 语音之间插入 VocalSound 事件，起止有标注")
    add_picture_fit(slide, "图7_事件时间轴.png", 0.45, 1.45, 7.55, 2.75)
    add_picture_fit(slide, "图8_边界误差.png", 8.15, 1.45, 4.7, 2.75)
    add_text(slide, 0.6, 4.5, 7.4, 2.4, [
        "声纹：CAM++ 在真实老人语音上 EER 0.000，MFCC 0.104；三段模板比单段同人相似度高 0.039。",
        "事件：分类别阈值校准把咳嗽 F1 从 0.491 提到 0.727；清嗓仍只有 0.460，是主要短板。",
        "边界：帧级细化把误差压到几十毫秒；YAMNet 仍是 0.48 s 窗口粒度，起点偏早 0.5–0.7 秒。",
    ], size=12.5, color=GRAY)
    add_text(slide, 8.15, 4.55, 4.7, 2.2, [
        "本阶段范围",
        "桌面端离线模型与公开数据对照实验",
        "后续：ERes2NetV2、FSD50K、板端部署与整机联调",
    ], size=11, color=GRAY)
    add_footer(slide, 4, "所有数值来自 02_实验结果 的原始 JSON/CSV；拼接录音明确标注为真实片段拼接，非现场实录")

    notes = [
        "开场：D 模块做两件事——声纹识别和声音事件检测，都是桌面端离线模型。"
        "这条链路里 D 只给候选和事件，由 C 与患者确认。",
        "声纹用 SeniorTalk 19 位老人。CAM++ 的 EER 是 0，MFCC 是 0.104；"
        "陌生人误接受 CAM++ 0 条、MFCC 4 条；三段模板比单段同人相似度高 0.039。",
        "事件用 VocalSound 真实咳嗽清嗓，加 SeniorTalk 正常语音做负样本。"
        "规则基线咳嗽 F1 0.491，YAMNet 固定阈值 0.657，分类别校准后 0.727；清嗓 0.460 仍是短板。",
        "连续录音是真实片段拼接，不是现场实录。规则基线帧级细化后边界误差 64/32 毫秒；"
        "YAMNet 还是 0.48 秒窗口粒度，起点偏早 0.5–0.7 秒。结论：声纹提升明确，事件校准有效，"
        "清嗓和窗口粒度是下一步。",
    ]
    for slide, text in zip(prs.slides, notes):
        slide.notes_slide.notes_text_frame.text = text

    prs.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    build()
