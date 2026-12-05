"""按 D 模块范例的版式，重排 B 模块第二、三阶段汇报（4 页：标题页 + 三页内容）。

版式取自《离线复诊登记助手 D 模块 · final》：
深蓝 00467A / 主色 005DA2 / 强调 5197D5 / 分隔线 CFDFED / 正文灰 5A6378；
标题页有大号章节号、议程、主题横带、引导问题；内容页有左上章节方块、竖排导轨、
底部蓝线、页码。**内容文字保持原样，只换版式。**

注意：**最终版已由作者手工定稿**（`report/第二次汇报B模块12.5.pptx`）。
本脚本只生成草稿，输出到 `report/阶段二三汇报_草稿.pptx`，不会覆盖定稿。
若要重排，先改本脚本的文案再对比生成结果。

    python -m b_module.tools.make_stage23_deck_v2
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt

W, H = 33.87, 19.05
DEEP = RGBColor(0x00, 0x46, 0x7A)
PRIMARY = RGBColor(0x00, 0x5D, 0xA2)
ACCENT = RGBColor(0x51, 0x97, 0xD5)
LINE = RGBColor(0xCF, 0xDF, 0xED)
GREY = RGBColor(0x5A, 0x63, 0x78)
DARK = RGBColor(0x1A, 0x24, 0x33)
BIGNUM = RGBColor(0xD8, 0xE2, 0xEC)
PANEL = RGBColor(0xF6, 0xFA, 0xFD)
PANEL_HL = RGBColor(0xE5, 0xF3, 0xFC)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
GREEN = RGBColor(0x1F, 0x7A, 0x4D)
AMBER = RGBColor(0xA3, 0x57, 0x00)

FONT = "微软雅黑"
LOGO = Path(__file__).resolve().parents[1] / ".cache" / "assets" / "logo_20_3.2cm.png"
OUT = Path(__file__).resolve().parents[1] / "report" / "阶段二三汇报_草稿.pptx"

RAILS = ("流式识别", "端点检测", "语流与情感", "对话理解", "语音播报")
RAIL_TOPS = (3.2, 6.4, 9.5, 12.5, 15.5)
ACTIVE_RAIL = 2


def _ea(run, name: str = FONT) -> None:
    rpr = run._r.get_or_add_rPr()
    ea = rpr.find(qn("a:ea"))
    if ea is None:
        ea = rpr.makeelement(qn("a:ea"), {})
        rpr.append(ea)
    ea.set("typeface", name)


def text(slide, x, y, w, h, content, *, size=14, bold=False, color=DARK,
         align=PP_ALIGN.LEFT, spacing=1.2, anchor=MSO_ANCHOR.TOP):
    box = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    frame = box.text_frame
    frame.word_wrap = True
    frame.vertical_anchor = anchor
    frame.margin_left = frame.margin_right = Cm(0.05)
    frame.margin_top = frame.margin_bottom = Cm(0.02)
    for index, line in enumerate(content.split("\n")):
        para = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        para.alignment = align
        para.line_spacing = spacing
        run = para.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = FONT
        _ea(run)
    return box


def rect(slide, x, y, w, h, fill, *, line_color=None, shape=MSO_SHAPE.RECTANGLE,
         line_width=1.0):
    item = slide.shapes.add_shape(shape, Cm(x), Cm(y), Cm(w), Cm(h))
    item.fill.solid()
    item.fill.fore_color.rgb = fill
    if line_color is None:
        item.line.fill.background()
    else:
        item.line.color.rgb = line_color
        item.line.width = Pt(line_width)
    item.shadow.inherit = False
    style = item._element.find(qn("p:style"))
    if style is not None:
        item._element.remove(style)
    return item


def arrow(slide, x1, y1, x2, y2, *, color=ACCENT, width=1.4):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                      Cm(x1), Cm(y1), Cm(x2), Cm(y2))
    line.line.color.rgb = color
    line.line.width = Pt(width)
    ln = line.line._get_or_add_ln()
    ln.append(ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"}))
    return line


def rail(slide, index: int, label: str) -> None:
    top = RAIL_TOPS[index]
    box = text(slide, 0.45, top, 1.2, 2.4, "\n".join(label), size=13, bold=True,
               color=GREY, align=PP_ALIGN.CENTER, spacing=0.88)
    if index == ACTIVE_RAIL:
        box.text_frame.paragraphs[0].runs[0].font.color.rgb = PRIMARY


def content_chrome(slide, page_index: int, kicker: str, title: str, total: int) -> None:
    rect(slide, 0.4, 0.4, 2.3, 1.9, RGBColor(0x0A, 0x57, 0x98), shape=MSO_SHAPE.PARALLELOGRAM)
    text(slide, 0.7, 0.95, 1.7, 1.0, "02", size=26, bold=True, color=WHITE,
         align=PP_ALIGN.CENTER)
    if LOGO.is_file():
        slide.shapes.add_picture(str(LOGO), Cm(30.2), Cm(0.3), Cm(3.2), Cm(3.2))
    for index, label in enumerate(RAILS):
        rail(slide, index, label)
    rect(slide, 0.0, RAIL_TOPS[ACTIVE_RAIL] - 0.1, 0.2, 2.6, PRIMARY)
    text(slide, 3.6, 0.9, 26.0, 1.3, title, size=28, bold=True, color=PRIMARY)
    text(slide, 3.2, 2.6, 27.0, 0.6, kicker, size=18, color=GREY)
    rect(slide, 3.2, 2.3, 26.6, 0.04, LINE)
    rect(slide, 0.0, 18.8, W, 0.2, DEEP)
    text(slide, 31.0, 18.0, 2.1, 0.6, f"{page_index:02d} / {total:02d}", size=14,
         bold=True, color=GREY, align=PP_ALIGN.RIGHT)


def title_page(prs) -> None:
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    rect(slide, 0.0, 0.0, W, 0.3, DEEP)
    rect(slide, 0.0, 18.8, W, 0.3, DEEP)
    text(slide, 2.3, 2.4, 8.5, 0.6, "PART 02 / 05", size=14, bold=True, color=GREY)
    text(slide, 2.0, 3.2, 9.2, 6.4, "02", size=154, bold=True, color=BIGNUM, spacing=0.85)
    rect(slide, 20.5, 3.5, 0.03, 5.6, LINE)
    agenda = ("模块任务", "本阶段的改动", "结果")
    for index, item in enumerate(agenda):
        y = 4.1 + index * 1.9
        rect(slide, 20.8, y + 0.2, 0.2, 0.2, PRIMARY)
        text(slide, 21.6, y, 10.8, 0.6, item, size=14, bold=True, color=DARK)
    rect(slide, 0.0, 9.9, W, 3.4, PRIMARY)
    rect(slide, 0.0, 13.3, W, 0.2, DEEP)
    text(slide, 2.3, 10.5, 8.6, 2.2, "语流与情感", size=48, bold=True, color=WHITE)
    text(slide, 11.6, 11.2, 11.4, 0.8, "旁路线索：停顿、语速、情感", size=20, bold=True, color=WHITE)
    text(slide, 23.6, 11.2, 6.2, 0.8, "汇报人：刘皓宇", size=20, bold=True, color=WHITE)
    text(slide, 30.4, 9.9, 2.8, 3.1, ">", size=54, bold=True, color=ACCENT,
         align=PP_ALIGN.CENTER, anchor=MSO_ANCHOR.MIDDLE)
    rect(slide, 2.3, 14.4, 30.5, 0.04, LINE)
    text(slide, 2.3, 14.6, 28.9, 1.7,
         "“这句话停了三次，语速也偏慢。”  下一问要不要拆开？", size=24, bold=True, color=GREY)
    text(slide, 31.0, 18.0, 2.1, 0.6, "01 / 04", size=14, bold=True, color=GREY,
         align=PP_ALIGN.RIGHT)
    if LOGO.is_file():
        slide.shapes.add_picture(str(LOGO), Cm(30.2), Cm(0.5), Cm(3.2), Cm(3.2))
    slide.notes_slide.notes_text_frame.text = (
        "讲三件事：本阶段的任务、本阶段的改动、测试结果。"
    )


def module_box(slide, x, y, w, h, name, detail, *, highlight=False):
    rect(slide, x, y, w, h, PANEL_HL if highlight else PANEL,
         line_color=PRIMARY if highlight else LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE,
         line_width=1.6 if highlight else 1.0)
    text(slide, x + 0.3, y + 0.25, w - 0.6, 0.8, name, size=15, bold=True,
         color=PRIMARY if highlight else DARK)
    text(slide, x + 0.3, y + 1.05, w - 0.6, h - 1.3, detail, size=10.5, color=GREY,
         spacing=1.2)


def slide_flow(slide, total: int) -> None:
    content_chrome(slide, 2, "第二阶段  ·  新任务", "本模块定位", total)
    text(slide, 3.2, 3.5, 27.0, 1.5,
         "B 的任务变化：不再执行判停与收尾。\n"
         "新增停顿、语速、情感这些检测对象，最后输出一条语流情感结论给 C。",
         size=14, color=DARK, spacing=1.35)
    text(slide, 3.2, 5.2, 27.0, 0.7,
         "B 与 D 收到同一份轮次音频；C 只在本轮回复定稿前取用线索，超时则用默认问法。",
         size=11.5, color=GREY)

    module_box(slide, 3.2, 6.4, 5.4, 3.2, "A 采集与判停", "阵列收音 / 唤醒\n判停 / 最终转写")
    module_box(slide, 11.6, 6.4, 6.0, 3.2, "C 对话与理解", "理解转写 / 决定问法\n草稿与确认")
    module_box(slide, 20.6, 6.4, 5.6, 3.2, "E 播报与门控", "离线合成 / 播放\n听播分时")
    module_box(slide, 6.4, 12.0, 6.8, 3.0, "B 语流与情感",
               "停顿 / 语速 / 情感\n→ 语流情感结论\nPARALINGUISTIC_RESULT", highlight=True)
    module_box(slide, 15.2, 12.0, 6.4, 3.0, "D 声纹与声音事件",
               "档案候选 / 咳嗽等事件\n音频同 B，来自 A")

    arrow(slide, 8.6, 8.0, 11.6, 8.0)
    text(slide, 8.5, 7.3, 3.2, 0.5, "最终转写", size=9.5, color=GREY, align=PP_ALIGN.CENTER)
    arrow(slide, 17.6, 8.0, 20.6, 8.0)
    text(slide, 17.5, 7.3, 3.2, 0.5, "播报请求", size=9.5, color=GREY, align=PP_ALIGN.CENTER)
    arrow(slide, 6.6, 9.6, 8.6, 12.0)
    text(slide, 3.4, 10.7, 3.4, 0.5, "轮次音频", size=9.5, color=GREY)
    arrow(slide, 13.2, 12.0, 14.6, 9.6)
    text(slide, 12.0, 10.6, 3.2, 0.5, "旁路线索", size=9.5, color=GREY, align=PP_ALIGN.CENTER)
    arrow(slide, 16.8, 12.0, 15.4, 9.6)
    text(slide, 16.4, 10.6, 3.4, 0.5, "档案 / 事件", size=9.5, color=GREY)

    arrow(slide, 23.4, 9.6, 23.4, 16.5)
    arrow(slide, 23.4, 16.5, 5.4, 16.5)
    arrow(slide, 5.4, 16.5, 5.4, 9.6)
    text(slide, 11.0, 16.65, 13.0, 0.6,
         "播报结束、C 回执处理后，E 通知 A 开下一轮麦", size=10, color=GREY,
         align=PP_ALIGN.CENTER)


def _card(slide, x, top, width, height, number: str, head: str, lines, *, accent=PRIMARY):
    rect(slide, x, top, width, height, PANEL, line_color=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    rect(slide, x, top, 0.14, height, accent)
    text(slide, x + 0.55, top + 0.3, 1.6, 1.0, number, size=26, bold=True, color=accent)
    text(slide, x + 1.55, top + 0.45, width - 2.1, 1.2, head, size=14, bold=True)
    body = "\n".join(lines)
    text(slide, x + 0.55, top + 1.75, width - 1.1, height - 2.1, body, size=10.5,
         color=GREY, spacing=1.45)


def slide_changes(slide, total: int) -> None:
    content_chrome(slide, 3, "第二阶段  ·  新改动", "本阶段的新增修改", total)
    width, gap, top, height = 8.6, 0.6, 4.0, 7.4
    cards = [
        ("1", "判停逻辑不变，改由 A 调用",
         ["代码仍在 B 文件区域",
          "由 A 主动调用",
          "B 不再发停止信号（TURN_STOP）",
          "输入：A 的轮次音频",
          "（16 kHz 单声道 PCM）"], PRIMARY),
        ("2", "情感判四类 + 问法建议",
         ["emotion2vec（情感模型）整轮音频 → 9 类概率",
          "合并成开心、难过、生气、中性 4 类",
          "取最高并留分数；分数不足记未知",
          "再与停顿、语速合成问法建议",
          "拆问 / 重述 / 不改，交给 C"], AMBER),
        ("3", "先用公开数据集测",
         ["老年对话语音库（SeniorTalk）16 轮",
          "中文情感语音库（ESD）17500 段",
          "现场录音等硬件就绪后再补"], GREEN),
    ]
    for index, (number, head, lines, accent) in enumerate(cards):
        _card(slide, 3.2 + index * (width + gap), top, width, height, number, head, lines,
              accent=accent)

    rect(slide, 3.2, 11.95, 27.0, 1.5, PANEL, line_color=LINE, shape=MSO_SHAPE.ROUNDED_RECTANGLE)
    text(slide, 3.8, 12.2, 25.8, 1.1,
         "B 只回一条：语流情感结论（PARALINGUISTIC_RESULT）→ C；"
         "三处改动都只影响“下一问怎么问”，不动判停与转写。",
         size=12, color=DARK)
    text(slide, 3.2, 14.0, 27.0, 0.8,
         "测试证据：轮次音频就绪（TURN_AUDIO_READY）→ 语流情感结论（PARALINGUISTIC_RESULT）；"
         "16 轮 / 27 个停顿；ESD 500 条测试。", size=10.5, color=GREY, spacing=1.35)


def slide_results(slide, total: int) -> None:
    content_chrome(slide, 4, "第二阶段  ·  结果", "单模块测试结果", total)
    blocks = [
        ("27 / 27", "停顿检出",
         "16 轮里 27 个停顿全部检出。\n边界偏差 ±51 ms——去掉与转写口径的\n固定偏移后的离散。", PRIMARY),
        ("0.92", "情感分类 F1（分类综合得分）",
         "ESD 中文测试 500 条，4 类各算再平均。\n对照模型 SenseVoice 0.56，\n它有一半样本给不出标签。", GREEN),
        ("4 / 4", "拆问",
         "4 个该拆的问题全部拆开。\n其余 25 轮没有拆，代价是多 4 轮。\n“该拆”按设计停顿 ≥800 ms 判定。", AMBER),
    ]
    width, gap, top = 8.8, 0.4, 3.85
    for index, (big, head, sub, color) in enumerate(blocks):
        x = 3.2 + index * (width + gap)
        rect(slide, x, top, width, 7.0, PANEL, line_color=LINE,
             shape=MSO_SHAPE.ROUNDED_RECTANGLE)
        text(slide, x + 0.5, top + 0.3, width - 1.0, 1.4, big, size=38, bold=True, color=color)
        text(slide, x + 0.5, top + 1.9, width - 1.0, 0.8, head, size=13, bold=True)
        text(slide, x + 0.5, top + 2.85, width - 1.0, 3.0, sub, size=10.5, color=GREY, spacing=1.4)

    text(slide, 3.2, 11.5, 27.0, 0.9,
         "单轮耗时：语流 0.5 ms、SenseVoice 254 ms、emotion2vec 401 ms——笔记本实测，未上树莓派。",
         size=12, color=GREY)
    text(slide, 3.2, 12.6, 27.0, 1.6,
         "口径说明：停顿参考取数据集转写的句子起止时间（非人耳听辨）；"
         "情感给不出标签（unknown）按错处理；拆问的“应拆”按设计停顿是否达到阈值判定。",
         size=10.5, color=GREY, spacing=1.4)


def build(out: Path = OUT) -> Path:
    prs = Presentation()
    prs.slide_width = Cm(W)
    prs.slide_height = Cm(H)
    title_page(prs)
    for fn in (slide_flow, slide_changes, slide_results):
        slide = prs.slides.add_slide(prs.slide_layouts[6])
        fn(slide, 4)
    prs.slides[1].notes_slide.notes_text_frame.text = (
        "先看 B 的定位。本阶段新增停顿、语速、情感这些检测对象，最后输出一条语流情感结论给 C。"
    )
    prs.slides[2].notes_slide.notes_text_frame.text = (
        "改了三处。第一，判停逻辑没变，改由 A 主动调用。第二，用 emotion2vec 模型，检出开心、难过、生气、中性四种情感；把停顿、语速、情感三种信息合成一个下一问问法建议交给 C。第三，先用公开数据集测：老年对话语音库 16 轮、中文情感语音库 17500 段。"
    )
    prs.slides[3].notes_slide.notes_text_frame.text = (
        "结果：一，停顿检出效果非常好，偏差很小；二，情感分类 F1 达到 0.92；三，4 个需要拆开的问题全部检测。"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.tools.make_stage23_deck_v2")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    path = build(args.out)
    print(f"已写出 {path}（4 页：标题页 + 3 页内容）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())













