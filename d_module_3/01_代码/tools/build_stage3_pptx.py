# -*- coding: utf-8 -*-
"""生成第三阶段 6 页正式汇报 PPTX（含演示视频）。"""
from __future__ import annotations

import os

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(BASE, "..", "04_汇报材料", "图_第三阶段")
FIG_OLD = os.path.join(BASE, "..", "04_汇报材料", "图")
OUT = os.path.join(BASE, "..", "04_汇报材料", "D模块第三阶段汇报.pptx")
VIDEO = os.path.join(BASE, "..", "05_演示", "D模块第三阶段演示视频.mp4")
POSTER = os.path.join(BASE, "..", "05_演示", "第三阶段视频封面.png")

NAVY = RGBColor(0x1F, 0x38, 0x64)
BLUE = RGBColor(0x2F, 0x6F, 0xD0)
ORANGE = RGBColor(0xC7, 0x7C, 0x0A)
AMBER = RGBColor(0x9A, 0x62, 0x00)
GREEN = RGBColor(0x2F, 0x8F, 0x5B)
RED = RGBColor(0xB0, 0x3A, 0x2E)
GRAY = RGBColor(0x4F, 0x5B, 0x6B)
MUTED = RGBColor(0x87, 0x92, 0xA3)
LIGHT = RGBColor(0xF2, 0xF5, 0xFA)
LINE = RGBColor(0xD5, 0xDD, 0xE8)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "微软雅黑"


def add_text(slide, x, y, w, h, lines, size=14, color=GRAY, bold=False,
             align=PP_ALIGN.LEFT, space=5):
    box = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    frame = box.text_frame
    frame.word_wrap = True
    for i, text in enumerate(lines):
        paragraph = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
        paragraph.alignment = align
        paragraph.space_after = Pt(space)
        run = paragraph.add_run()
        run.text = text
        run.font.size = Pt(size)
        run.font.color.rgb = color
        run.font.bold = bold
        run.font.name = FONT
    return box


def add_title(slide, title, subtitle=None):
    add_text(slide, 0.55, 0.28, 12.2, 0.65, [title], size=25, color=NAVY,
             bold=True)
    if subtitle:
        add_text(slide, 0.57, 0.95, 12.2, 0.4, [subtitle], size=12, color=GRAY)


def add_picture_fit(slide, path, x, y, w, h):
    with Image.open(path) as image:
        iw, ih = image.size
    scale = min(w / iw, h / ih)
    pw, ph = iw * scale, ih * scale
    slide.shapes.add_picture(path, Inches(x + (w - pw) / 2),
                             Inches(y + (h - ph) / 2), Inches(pw), Inches(ph))


def add_badge(slide, x, y, w, h, label, value, note, color=BLUE):
    shape = slide.shapes.add_shape(1, Inches(x), Inches(y), Inches(w), Inches(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT
    shape.line.color.rgb = LINE
    add_text(slide, x + 0.12, y + 0.06, w - 0.24, 0.26, [label], size=10,
             color=GRAY)
    add_text(slide, x + 0.12, y + 0.30, w - 0.24, 0.42, [value], size=19,
             color=color, bold=True)
    add_text(slide, x + 0.12, y + h - 0.30, w - 0.24, 0.25, [note], size=8,
             color=MUTED)


def add_footer(slide, page, note):
    add_text(slide, 0.55, 7.14, 11.4, 0.25, [note], size=8, color=MUTED)
    add_text(slide, 12.25, 7.14, 0.6, 0.25, ["%d / 6" % page], size=9,
             color=MUTED)


def add_table(slide, x, y, w, h, rows, col_widths=None, font_size=10,
              header=True):
    shape = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y),
                                   Inches(w), Inches(h))
    table = shape.table
    if col_widths:
        total = float(sum(col_widths))
        for i, width in enumerate(col_widths):
            table.columns[i].width = Inches(w * width / total)
    for r, row in enumerate(rows):
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.04)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            cell.fill.solid()
            if header and r == 0:
                cell.fill.fore_color.rgb = NAVY
                color, bold = WHITE, True
            else:
                cell.fill.fore_color.rgb = LIGHT if r % 2 == 0 else WHITE
                color, bold = GRAY, False
            frame = cell.text_frame
            frame.word_wrap = True
            paragraph = frame.paragraphs[0]
            paragraph.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
            run = paragraph.add_run()
            run.text = str(value)
            run.font.size = Pt(font_size)
            run.font.color.rgb = color
            run.font.bold = bold
            run.font.name = FONT
    return table


def scene_picture(slide, x, y, w, h, name, old=False):
    path = os.path.join(FIG_OLD if old else FIG, name)
    add_picture_fit(slide, path, x, y, w, h)


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # P1 总览
    slide = prs.slides.add_slide(blank)
    add_title(slide, "D 模块第三阶段：声纹与事件支路收尾",
              "同口径模型对照 · 阈值校准 · 冻结配置 · C 接口验收")
    add_text(slide, 0.6, 1.5, 4.25, 3.8, [
        "本阶段回答三个问题",
        "声纹选谁：CAM++ 与 ERes2NetV2 在同一批 SeniorTalk 42 条测试上对照。",
        "事件怎么报：按类别校准阈值与合并策略，连续录音留出验证。",
        "最后怎么交：固定配置、8 个 D→C 分支、桌面耗时与板端脚本。",
        "口径：真实公开语音 + 构造样例只做回归；没有把桌面端写成板端。",
    ], size=12, color=GRAY, space=10)
    scene_picture(slide, 4.95, 1.45, 7.75, 3.9, "图1_技术路线.png", old=True)
    add_badge(slide, 0.6, 5.45, 2.95, 1.05, "CAM++ 测试 EER", "3.68%",
              "290 对试对；ERes2NetV2 4.80%")
    add_badge(slide, 3.75, 5.45, 2.95, 1.05, "连续录音事件 F1", "0.531",
              "测试 6 条 / 119.9 秒")
    add_badge(slide, 6.9, 5.45, 2.95, 1.05, "D → C 分支", "8 / 8",
              "档案 / 陌生人 / 本人 / 旁人")
    add_badge(slide, 10.05, 5.45, 2.65, 1.05, "单元测试", "26 / 26",
              "含对话登记 15/15 回归", GREEN)
    add_footer(slide, 1, "第三阶段冻结数据：SeniorTalk 19 人、42 条测试；VocalSound 232 条 + 连续录音 6 条。")

    # P2 声纹模型
    slide = prs.slides.add_slide(blank)
    add_title(slide, "声纹模型与登记策略：CAM++ 胜出",
              "SeniorTalk：5 开发 / 10 登记 / 4 未登记；三段模板；阈值只在开发集选")
    scene_picture(slide, 0.35, 1.35, 8.3, 5.65, "图1_声纹模型与登记策略.png")
    add_text(slide, 8.85, 1.4, 4.0, 5.6, [
        "CAM++：候选正确 18/21（85.7%），EER 0.0368；ERes2NetV2：17/21（81.0%），EER 0.0480。",
        "两者错指 0、未登记误接受 0、未登记正确拒识 8/8。",
        "1 → 2 → 3 段模板 EER：CAM++ .1328 → .0573 → .0368；单段明显不足。",
        "5 dB 背景语音：CAM++ 33.3%，ERes2NetV2 42.9%；极端噪声下 ERes2 更稳，但整体正确率仍低于 CAM++。",
        "冻结 CAM++：26.97 MB，桌面 P50 45 ms / P90 114 ms；ERes2NetV2 为 68.13 MB、292 / 781 ms。",
        "有声门槛 1.2 秒挡下 13/42 条；保留 too_short 重说回退，不混入相似度统计。",
    ], size=10.6, color=GRAY, space=9)
    add_footer(slide, 2, "失败例：CAM++ 假拒 spk0061_t1（5470 ms，0.5706 < 0.61）；ERes2NetV2 假拒 spk0036_t2（0.6645 < 0.67，差 0.0055）。")

    # P3 事件片段
    slide = prs.slides.add_slide(blank)
    add_title(slide, "事件片段：联合校准把清嗓召回拉起来",
              "开发集片段准确率 ≥ 0.65 的候选中，取开发连续录音 F1 最高；最终咳嗽 0.65、清嗓 0.15")
    scene_picture(slide, 0.35, 1.35, 7.35, 2.72, "图3_事件阈值校准.png")
    scene_picture(slide, 0.35, 4.28, 7.05, 2.5, "图4_事件片段对照.png")
    add_badge(slide, 7.95, 1.4, 1.55, 1.05, "咳嗽 F1", "0.709", ".657 → .709")
    add_badge(slide, 9.6, 1.4, 1.55, 1.05, "清嗓 F1", "0.490", ".423 → .490")
    add_badge(slide, 11.25, 1.4, 1.55, 1.05, "四类准确率", "0.733", "固定 .716", GREEN)
    add_text(slide, 7.95, 2.72, 4.85, 4.2, [
        "固定 0.50：咳嗽 .657 / 清嗓 .423 / 准确率 .716。",
        "片段校准 .91/.33：.727 / .460 / .772。",
        "第三阶段 .65/.15：.709 / .490 / .733。",
        "清嗓召回从 .640 提到 .760，但查准只有 .362；四类准确率被更多近似声响误报拉低。",
        "测试片段 232 条：62 条单标签错例（43 漏报、19 误报）；喷嚏误报和清嗓被判成咳嗽是主因。",
        "口径：逐类指标是二分类检测；混淆矩阵按分数较高且过阈值的类别做单标签。",
    ], size=10.8, color=GRAY, space=8)
    add_footer(slide, 3, "阈值选择：开发集网格扫描；测试集只评测一次。固定阈值为 0.50，片段校准为 0.91/0.33，第三阶段为 0.65/0.15。")

    # P4 连续录音与 C
    slide = prs.slides.add_slide(blank)
    add_title(slide, "连续录音：召回提高，误报也升高",
              "6 条测试录音 / 119.9 秒 / 24 个目标事件；时间容差 600 ms；拼接自真实片段")
    scene_picture(slide, 0.35, 1.34, 6.8, 2.28, "图5_连续录音对照.png")
    scene_picture(slide, 0.55, 3.77, 6.3, 3.05, "图7_连续录音示例.png")
    add_badge(slide, 7.55, 1.4, 2.2, 1.0, "事件 F1", "0.531",
              "固定 .372 / 片段校准 .410")
    add_badge(slide, 9.9, 1.4, 2.2, 1.0, "漏报率", "0.458",
              "固定和片段校准均为 .667", AMBER)
    add_text(slide, 7.55, 2.65, 5.1, 4.2, [
        "代价：每分钟误报 3.50 → 6.00；第三阶段是召回优先操作点。",
        "起点误差 +62.7 ms、终点误差 −40.4 ms；误报来自近似声响和清嗓/咳嗽混淆。",
        "C 核实：本人回答“是” → symptom_followup；旁人回答“否” → ignore_bystander；未答 → ask_owner。",
        "迟到结果 → ignore_late_event；无事件 → normal_flow。",
        "模拟 C 消费端 8/8 通过；真实 C 进程需 Python 3.10+，当前未连。",
        "演示片段重点：已登记人与陌生人区分、本人咳嗽与旁人咳嗽核实。",
    ], size=10.8, color=GRAY, space=9)
    add_footer(slide, 4, "误报例：喷嚏 test_other_Sneeze_f3291 的咳嗽分 0.988，被报成咳嗽；漏报例：test_cough_Cough_f1964 两类分数 0.0039/0.000。")

    # P5 冻结与耗时
    slide = prs.slides.add_slide(blank)
    add_title(slide, "冻结配置与桌面端耗时",
              "模型、阈值、回退边界写进 frozen_stage3.json；耗时为已解码音频、单线程 ONNX")
    add_text(slide, 0.58, 1.42, 6.1, 0.3, ["冻结配置"], size=14, color=NAVY, bold=True)
    add_table(slide, 0.58, 1.8, 6.15, 2.9, [
        ["支路", "冻结内容"],
        ["声纹", "CAM++ / 阈值 0.61 / 最短 1200 ms / 3 段模板"],
        ["事件", "YAMNet / 咳嗽 0.65 / 清嗓 0.15 / 按类别独立"],
        ["窗口", "960 / 480 ms；合并 520 ms；最短事件 100 ms"],
        ["回退", "过短或低于阈值 → 重说/选档；事件归属 → C 确认"],
    ], col_widths=[0.75, 3.3], font_size=9.8)
    add_text(slide, 0.58, 4.95, 6.15, 1.5, [
        "冻结文件：config/frozen_stage3.json",
        "模型：CAM++（26.97 MB）、ERes2NetV2（68.13 MB）、YAMNet（3.94 MB）",
        "第三方权重不入库，fetch 脚本按 SHA256 下载。",
    ], size=10.5, color=GRAY, space=9)
    add_text(slide, 7.05, 1.42, 5.6, 0.3, ["桌面端单轮 P50 / P90（ms）"], size=14,
             color=NAVY, bold=True)
    add_table(slide, 7.05, 1.8, 5.55, 2.35, [
        ["分支", "P50", "P90"],
        ["CAM++ 声纹", "45", "114"],
        ["ERes2NetV2 声纹", "292", "781"],
        ["YAMNet 事件", "11", "32"],
        ["CAM++ + YAMNet", "56", "145"],
    ], col_widths=[2.1, 1.0, 1.0], font_size=10.5)
    add_text(slide, 7.05, 4.35, 5.6, 1.4, [
        "不含麦克风采集、C 追问和 E 播放。",
        "树莓派板端尚未复测；tools/pi_stage3.sh 与 benchmark_stage3.py 已备。",
        "真实 C 进程未连；本轮使用模拟消费端验证接口。",
    ], size=10.5, color=GRAY, space=9)
    add_badge(slide, 7.05, 5.8, 1.65, 0.85, "单元测试", "26 / 26", "", GREEN)
    add_badge(slide, 8.85, 5.8, 1.65, 0.85, "对话回归", "15 / 15", "", GREEN)
    add_badge(slide, 10.65, 5.8, 1.95, 0.85, "D → C", "8 / 8", "", GREEN)
    add_footer(slide, 5, "耗时环境：Windows / Python 3.8.10 / AMD64，单线程 ONNX；板端数字未生成，未拿桌面结果冒充。")

    # P6 视频与收尾
    slide = prs.slides.add_slide(blank)
    add_title(slide, "演示视频与最终收尾",
              "两个必须保留的演示片段；左侧视频可点击播放（约 92 秒）")
    if os.path.exists(VIDEO):
        poster = POSTER if os.path.exists(POSTER) else None
        slide.shapes.add_movie(VIDEO, Inches(0.65), Inches(1.55),
                               Inches(6.8), Inches(3.825),
                               poster_frame_image=poster, mime_type="video/mp4")
    else:
        add_text(slide, 0.75, 2.1, 6.2, 1.0, ["视频未生成"], size=18, color=RED)
    add_text(slide, 0.65, 5.48, 6.8, 0.35,
             ["演示一：已登记 / 陌生人 / 太短；演示二：本人 / 旁人咳嗽"], size=10,
             color=GRAY)
    add_text(slide, 7.85, 1.5, 4.9, 4.7, [
        "已登记 spk0051_t0 → matched 0.9062；陌生人 spk0113_s0 → below_threshold 0.433；过短 spk0036_t0 → too_short 790 ms。",
        "本人咳嗽 → C 确认后 symptom_followup；旁人咳嗽 → ignore_bystander；未答 → ask_owner。",
        "交付：6 页 PPT、约 92 秒视频、第三阶段结果与失败例、接口回放、复跑脚本。",
        "仍有硬件/环境依赖：树莓派板端复测、ReSpeaker 实录、真实 C 进程、FSD50K/CN-Celeb。",
        "第三方音频与 28 MB / 68 MB ONNX 权重不入库，按文档下载。",
    ], size=10.4, color=GRAY, space=10)
    add_text(slide, 7.85, 6.25, 4.9, 0.45, ["桌面端收尾完成；硬件项保持待测。"],
             size=12, color=GREEN, bold=True)
    add_footer(slide, 6, "视频只包含结果与接口字段，不含第三方音频；演示脚本见 05_演示/第三阶段演示脚本.md。")

    notes = [
        "开场：第三阶段没有更换业务边界，而是把声纹和事件两条支路用同一批数据、同一开发/测试协议收口。"
        "测试集 42 条、公开片段 232 条、连续录音 6 条；阈值只在开发集选。",
        "声纹：CAM++ 和 ERes2NetV2 都在同一批 42 条上评测。CAM++ 正确 18/21、EER 0.0368，"
        "ERes2NetV2 17/21、0.0480，两者错指和未登记误接受都为 0。三段模板优于单段；"
        "极端 5 dB 噪声下 ERes2NetV2 更稳，但综合候选正确率、EER、体积和耗时仍选 CAM++。",
        "事件片段：固定 0.5 到第三阶段 .65/.15，咳嗽 F1 .657→.709，清嗓 F1 .423→.490；"
        "代价是片段准确率和查准下降。阈值是在开发集连续录音 F1 上选的，测试只评测一次。",
        "连续录音：F1 .372→.531、漏报 .667→.458，但每分钟误报从 3.50 升到 6.00。"
        "这说明事件支路仍是候选机制，必须由 C 核实。8 个模拟 C 分支全部通过，真实 C 进程未连。",
        "冻结：CAM++ .61、YAMNet .65/.15、合并 520 ms、最短 100 ms。"
        "桌面同轮 P50 56 ms / P90 145 ms。树莓派和真实 C 是剩余硬件/环境项，不伪造板端数据。",
        "收尾：演示视频重点展示已登记与陌生人的区分、本人咳嗽与旁人咳嗽的核实。"
        "交付内容与待办均已写入验收记录。",
    ]
    for slide, text in zip(prs.slides, notes):
        slide.notes_slide.notes_text_frame.text = text

    prs.save(OUT)
    print("saved", OUT)


if __name__ == "__main__":
    build()
