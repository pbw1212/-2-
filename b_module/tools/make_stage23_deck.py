"""生成第二、三阶段汇报用的 3 页幻灯片（1 分钟版）。

三页：整体流程（画全 A–E，突出 B）、本阶段三处改动、结果与口径。
文字只陈述事实，每个数字都带样本量与定义；备注里放逐页口播稿。
"""

from __future__ import annotations

import argparse
from pathlib import Path

from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Cm, Pt

W, H = 33.87, 19.05
BLUE = RGBColor(0x1A, 0x63, 0xB8)
DARK = RGBColor(0x12, 0x23, 0x3A)
GREY = RGBColor(0x5B, 0x66, 0x75)
LIGHT = RGBColor(0xF4, 0xF6, 0xF9)
LINE = RGBColor(0xDD, 0xE3, 0xEA)
B: RGBColor = RGBColor(0xE8, 0xF0, 0xFA)
GREEN = RGBColor(0x1F, 0x7A, 0x4D)
AMBER = RGBColor(0xA3, 0x57, 0x00)

FONT = "微软雅黑"
LOGO = Path(__file__).resolve().parents[1] / ".cache" / "assets" / "logo_20_3.2cm.png"
OUT = Path(__file__).resolve().parents[1] / "report" / "阶段二三汇报_3页.pptx"

SLIDES = [
    {
        "kicker": "第二阶段  ·  整体流程",
        "title": "本模块定位",
        "notes": (
            "先看流程。A 采音、判停、出最终转写；转写给 C，音频同时给 B 和 D；"
            "B 出停顿、语速、情感，D 出档案候选和声音事件，都交给 C；C 定下一问，E 播报；"
            "E 播完回执，A 再开麦。B 在旁路，不参与判停。"
        ),
    },
    {
        "kicker": "第二阶段  ·  改动",
        "title": "本阶段的新增修改",
        "notes": (
            "这一版改了三处：判停交给 A；用公开数据集先测；情感只在对照之后确定用哪个模型的置信度。"
        ),
    },
    {
        "kicker": "第二阶段  ·  结果",
        "title": "单模块测试结果",
        "notes": (
            "四个数。真实老年语音 16 轮里 27 个停顿全部检出；边界差去掉系统偏移后离散 51 毫秒；"
            "情感宏 F1 0.92，对照模型 0.56；4 轮该拆的全拆、其它 25 轮没拆。"
        ),
    },
]


def _ea(run, name: str = FONT) -> None:
    rpr = run._r.get_or_add_rPr()
    ea = rpr.find(qn("a:ea"))
    if ea is None:
        ea = rpr.makeelement(qn("a:ea"), {})
        rpr.append(ea)
    ea.set("typeface", name)


def text(slide, x, y, w, h, content, *, size=16, bold=False, color=DARK,
         align=PP_ALIGN.LEFT, line_spacing=1.25):
    box = slide.shapes.add_textbox(Cm(x), Cm(y), Cm(w), Cm(h))
    frame = box.text_frame
    frame.word_wrap = True
    for index, line in enumerate(content.split("\n")):
        para = frame.paragraphs[0] if index == 0 else frame.add_paragraph()
        para.alignment = align
        para.line_spacing = line_spacing
        run = para.add_run()
        run.text = line
        run.font.size = Pt(size)
        run.font.bold = bold
        run.font.color.rgb = color
        run.font.name = FONT
        _ea(run)
    return box


def rect(slide, x, y, w, h, fill, *, line_color=None, rounded=False, radius=0.06,
         line_width=1.0):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE if rounded else MSO_SHAPE.RECTANGLE,
        Cm(x), Cm(y), Cm(w), Cm(h))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    if line_color is None:
        shape.line.fill.background()
    else:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_width)
    if rounded:
        try:
            shape.adjustments[0] = radius
        except (IndexError, ValueError):
            pass
    shape.shadow.inherit = False
    style = shape._element.find(qn("p:style"))
    if style is not None:
        shape._element.remove(style)
    return shape


def arrow(slide, x1, y1, x2, y2, *, color=RGBColor(0x8F, 0xA3, 0xBA), width=1.4):
    line = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT,
                                      Cm(x1), Cm(y1), Cm(x2), Cm(y2))
    line.line.color.rgb = color
    line.line.width = Pt(width)
    ln = line.line._get_or_add_ln()
    tail = ln.makeelement(qn("a:tailEnd"), {"type": "triangle", "w": "med", "len": "med"})
    ln.append(tail)
    return line


def chrome(slide, index: int, kicker: str, title: str) -> None:
    rect(slide, 0, 0, W, 0.3, BLUE)
    text(slide, 2.2, 1.25, 24.0, 1.4, title, size=27, bold=True)
    text(slide, 2.2, 2.75, 24.0, 0.8, kicker, size=13, color=GREY)
    if LOGO.is_file():
        slide.shapes.add_picture(str(LOGO), Cm(30.3), Cm(0.85), Cm(3.0), Cm(3.0))
    rect(slide, 2.2, 18.35, W - 4.4, 0.05, LINE)
    text(slide, W - 4.6, 17.7, 3.0, 0.6, f"{index:02d} / 03", size=12, color=GREY,
         align=PP_ALIGN.RIGHT)


def module_box(slide, x, y, w, h, name, detail, *, highlight=False):
    fill = B if highlight else LIGHT
    border = BLUE if highlight else LINE
    rect(slide, x, y, w, h, fill, line_color=border, rounded=True,
         line_width=1.6 if highlight else 1.0)
    text(slide, x + 0.35, y + 0.3, w - 0.7, 0.85, name, size=15,
         bold=True, color=BLUE if highlight else DARK)
    text(slide, x + 0.35, y + 1.15, w - 0.7, h - 1.4, detail, size=10.5,
         color=GREY, line_spacing=1.2)


def label(slide, x, y, w, content, size=9.5, color=GREY, align=PP_ALIGN.CENTER):
    text(slide, x, y, w, 0.6, content, size=size, color=color, align=align)


def slide_flow(slide) -> None:
    module_box(slide, 1.9, 6.6, 5.6, 3.3, "A 采集与判停",
               "阵列收音 / 唤醒\n判停 / 最终转写")
    module_box(slide, 11.2, 6.6, 6.2, 3.3, "C 对话与理解",
               "理解转写 / 决定问法\n草稿与确认")
    module_box(slide, 21.2, 6.6, 6.0, 3.3, "E 播报与门控",
               "离线合成 / 播放\n听播分时")
    module_box(slide, 6.2, 12.3, 7.2, 3.1, "B 语流与情感",
               "停顿 / 语速 / 情感\nPARALINGUISTIC_RESULT", highlight=True)
    module_box(slide, 15.8, 12.3, 6.6, 3.1, "D 声纹与声音事件",
               "档案候选 / 咳嗽等事件\n音频同 B，来自 A")

    # 主链：A → C → E
    arrow(slide, 7.5, 8.25, 11.2, 8.25)
    label(slide, 7.4, 7.55, 3.9, "最终转写")
    arrow(slide, 17.4, 8.25, 21.2, 8.25)
    label(slide, 17.3, 7.55, 4.0, "播报请求")

    # 旁路：A → B → C，A → D → C
    arrow(slide, 5.6, 9.9, 8.4, 12.3)
    label(slide, 4.0, 10.9, 4.6, "轮次音频")
    arrow(slide, 12.6, 12.3, 14.4, 9.9)
    label(slide, 11.6, 10.9, 4.2, "旁路线索")
    arrow(slide, 17.6, 12.3, 15.6, 9.9)
    label(slide, 17.0, 10.9, 4.2, "档案 / 事件")

    # 回开麦：E → A
    arrow(slide, 24.2, 9.9, 24.2, 16.9, color=RGBColor(0xB9, 0xC4, 0xD0))
    arrow(slide, 24.2, 16.9, 4.7, 16.9, color=RGBColor(0xB9, 0xC4, 0xD0))
    arrow(slide, 4.7, 16.9, 4.7, 9.9, color=RGBColor(0xB9, 0xC4, 0xD0))
    label(slide, 11.0, 17.05, 12.0, "播报结束、C 回执处理后，E 通知 A 开下一轮麦")

    text(slide, 1.9, 3.9, 30.0, 1.6,
         "B 的任务变化：不再执行判停与收尾。\n"
         "新增：停顿与语速测量、情感识别、拆问 / 重述提示，输出一条 PARALINGUISTIC_RESULT。",
         size=14, color=DARK, line_spacing=1.3)
    text(slide, 1.9, 5.5, 30.0, 0.9,
         "B 与 D 收到同一份轮次音频；C 只在本轮回复定稿前取用线索，超时则用默认问法。",
         size=11.5, color=GREY)


def slide_changes(slide) -> None:
    rows = [
        ("原判停逻辑不变，但是由A主动调用", "B 不再发 TURN_STOP。\n"
                    "代码仍在 B 文件区域，但是由 A 自主调用。\n"
                    "输入：A 的轮次音频（16 kHz 单声道 PCM）。\n"
                    "输出：一条 PARALINGUISTIC_RESULT。"),
        ("先用公开数据集测试", "SeniorTalk 取两段对话，切出 16 轮带停顿的老年语音；\n"
                        "ESD 中文 1.75 万段做情感对照。现场录音等硬件就绪后再补。"),
        ("情感采用emotion2vec的置信度", "emotion2vec 给置信度分数。\n"
                              "SenseVoice 做标签对照，因为它在一半样本上给不出标签。"),
    ]
    top, height = 6.0, 3.4
    for index, (head, body) in enumerate(rows):
        y = top + index * (height + 0.75)
        text(slide, 2.2, y + 0.1, 1.4, 1.2, f"{index + 1}", size=30, bold=True, color=BLUE)
        text(slide, 4.4, y + 0.15, 12.0, 1.0, head, size=17, bold=True)
        text(slide, 4.4, y + 1.35, 12.4, 2.0, body, size=12, color=GREY, line_spacing=1.4)
        rect(slide, 17.6, y + 0.15, 0.05, 2.9, LINE)
    text(slide, 18.4, 6.2, 13.4, 0.8, "测试证据：", size=13, bold=True, color=DARK)
    text(slide, 18.4, 7.2, 13.2, 3.2,
         "TURN_AUDIO_READY → PARALINGUISTIC_RESULT\n"
         "16 轮 / 27 个停顿；ESD 500 条测试\n"
         "emotion2vec 宏 F1 0.924；SenseVoice 0.564",
         size=11, color=GREY, line_spacing=1.5)
    text(slide, 18.4, 10.9, 13.2, 1.4,
         "三处改动都只影响“下一问怎么问”，\n不影响判停与转写。", size=11, color=GREY)


def slide_results(slide) -> None:
    blocks = [
        ("27 / 27", "真实老年语音的停顿检出",
         "SeniorTalk 16 轮，按转写句界定义 27 个停顿，全部检出（召回 100%）。", BLUE),
        ("±51 ms", "边界差去掉系统偏移后的离散",
         "检出边界比转写句界固定早/晚约 0.32 秒，扣除后残差 ±51 ms，反映分段器稳定性。", GREEN),
        ("0.924", "情感四类宏平均 F1",
         "ESD 中文测试 500 条；对照 SenseVoice 0.564（50% 判 unknown）。", AMBER),
    ]
    width, gap, top = 9.6, 1.0, 5.9
    for i, (big, head, sub, color) in enumerate(blocks):
        x = 1.9 + i * (width + gap)
        rect(slide, x, top, width, 6.0, RGBColor(0xFA, 0xFB, 0xFD), line_color=LINE, rounded=True)
        text(slide, x + 0.55, top + 0.35, width - 1.1, 1.5, big, size=36, bold=True, color=color)
        text(slide, x + 0.55, top + 2.0, width - 1.1, 0.85, head, size=13, bold=True)
        text(slide, x + 0.55, top + 2.95, width - 1.1, 2.9, sub, size=10.5, color=GREY,
             line_spacing=1.35)

    text(slide, 1.9, 12.4, 30.0, 0.9,
         "拆问：设计停顿 ≥800 ms 的 4 轮全部拆开，其余 25 轮没有拆；代价是总轮次多 4 轮。",
         size=13, color=DARK)
    text(slide, 1.9, 13.5, 30.0, 0.9,
         "单轮耗时：语流 0.5 ms、SenseVoice 254 ms、emotion2vec 401 ms——笔记本实测，未上树莓派。",
         size=12, color=GREY)
    text(slide, 1.9, 14.6, 30.0, 1.6,
         "口径说明：停顿参考取数据集转写的句子起止时间（非人耳听辨）；"
         "情感 unknown 按错处理；拆问的“应拆”按设计停顿是否达到阈值判定。",
         size=10.5, color=GREY, line_spacing=1.4)


def build(out: Path = OUT) -> Path:
    prs = Presentation()
    prs.slide_width = Cm(W)
    prs.slide_height = Cm(H)
    blank = prs.slide_layouts[6]
    for index, meta in enumerate(SLIDES, start=1):
        slide = prs.slides.add_slide(blank)
        chrome(slide, index, meta["kicker"], meta["title"])
        if index == 1:
            slide_flow(slide)
        elif index == 2:
            slide_changes(slide)
        else:
            slide_results(slide)
        slide.notes_slide.notes_text_frame.text = meta["notes"]
    out.parent.mkdir(parents=True, exist_ok=True)
    prs.save(out)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.tools.make_stage23_deck")
    parser.add_argument("--out", type=Path, default=OUT)
    args = parser.parse_args(argv)
    path = build(args.out)
    print(f"已写出 {path}（3 页）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())




