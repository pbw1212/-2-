"""Canonical Phase 2 and Phase 3 evaluation text sets and structured speech_hints."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class EvalSample:
    sample_id: str
    dataset: str
    action: str
    text: str
    speech_hints: Optional[Dict[str, Any]] = None
    target_fields: List[str] = field(default_factory=list)
    note: str = ""


SHORT_FOLLOWUP_SAMPLES: List[EvalSample] = [
    EvalSample("sf_01", "short_followup", "ask_date", "请问您想约哪天？"),
    EvalSample("sf_02", "short_followup", "ask_dept", "请问您想挂哪个科室？"),
    EvalSample("sf_03", "short_followup", "ask_period", "请问您是上午还是下午来就诊？"),
    EvalSample("sf_04", "short_followup", "ask_duration", "这种情况持续几天了？"),
    EvalSample("sf_05", "short_followup", "ask_med", "最近有没有在吃什么药？"),
    EvalSample("sf_06", "short_followup", "reprompt", "请您再说一遍，我没听清。"),
]

MULTI_FIELD_CONFIRM_SAMPLES: List[EvalSample] = [
    EvalSample(
        "mfc_01",
        "multi_field_confirm",
        "restate_confirm",
        "康复科张医生，12月5日 14:30，对吗？",
        speech_hints={
            "rate": "slow",
            "key_fields": [
                {"field": "department_doctor", "spoken_text": "康复科张医生"},
                {"field": "date_time", "spoken_text": "12月5日 14:30"},
            ],
        },
        target_fields=["康复科", "张医生", "12月5日", "14:30"],
    ),
    EvalSample(
        "mfc_02",
        "multi_field_confirm",
        "restate_confirm",
        "我记的是持续三天，对吗？",
        speech_hints={
            "rate": "slow",
            "key_fields": [{"field": "duration", "spoken_text": "三天"}],
        },
        target_fields=["三天"],
        note="Duration correction verification",
    ),
    EvalSample(
        "mfc_03",
        "multi_field_confirm",
        "restate_confirm",
        "已帮您把日期改到2026-12-04下午，骨科李医生，对吗？",
        speech_hints={
            "rate": "slow",
            "key_fields": [
                {"field": "date_time", "spoken_text": "2026-12-04下午"},
                {"field": "department_doctor", "spoken_text": "骨科李医生"},
            ],
        },
        target_fields=["12月4日", "下午", "骨科", "李医生"],
    ),
    EvalSample(
        "mfc_04",
        "multi_field_confirm",
        "restate_confirm",
        "心内科王医生，12月8日上午09:30，目前服用阿司匹林，对吗？",
        speech_hints={
            "rate": "slow",
            "key_fields": [
                {"field": "department_doctor", "spoken_text": "心内科王医生"},
                {"field": "current_medication", "spoken_text": "阿司匹林"},
            ],
        },
        target_fields=["心内科", "王医生", "12月8日", "上午9点半", "阿司匹林"],
    ),
    EvalSample(
        "mfc_05",
        "multi_field_confirm",
        "restate_confirm",
        "您这次是呼吸科复诊，咳嗽伴胸闷五天，用过氨氯地平，对吗？",
        speech_hints={
            "rate": "slow",
            "key_fields": [
                {"field": "department", "spoken_text": "呼吸科"},
                {"field": "duration", "spoken_text": "五天"},
                {"field": "current_medication", "spoken_text": "氨氯地平"},
            ],
        },
        target_fields=["呼吸科", "咳嗽", "五天", "氨氯地平"],
    ),
    EvalSample(
        "mfc_06",
        "multi_field_confirm",
        "restate_confirm",
        "内分泌科门诊，12月10日 08:15，当前用药二甲双胍，对吗？",
        speech_hints={
            "rate": "slow",
            "key_fields": [
                {"field": "department", "spoken_text": "内分泌科"},
                {"field": "date_time", "spoken_text": "12月10日 08:15"},
                {"field": "current_medication", "spoken_text": "二甲双胍"},
            ],
        },
        target_fields=["内分泌科", "12月10日", "8点15", "二甲双胍"],
    ),
    EvalSample(
        "mfc_07",
        "multi_field_confirm",
        "saved",
        "已为您登记：神经内科张医生，12月12日下午两点，3号诊室候诊。",
        speech_hints={
            "rate": "normal",
            "key_fields": [
                {"field": "department_doctor", "spoken_text": "神经内科张医生"},
                {"field": "location", "spoken_text": "3号诊室"},
            ],
        },
        target_fields=["神经内科", "张医生", "12月12日", "下午两点", "3号诊室"],
    ),
    EvalSample(
        "mfc_08",
        "multi_field_confirm",
        "restate_confirm",
        "已将预约时段调整为周日上午10:00，中医科复诊，对吗？",
        speech_hints={
            "rate": "slow",
            "key_fields": [
                {"field": "time", "spoken_text": "上午10:00"},
                {"field": "department", "spoken_text": "中医科"},
            ],
        },
        target_fields=["周日", "上午10点", "中医科"],
    ),
]

LONG_FAQ_SAMPLES: List[EvalSample] = [
    EvalSample(
        "faq_01",
        "long_faq",
        "faq",
        "复诊请带好医保卡、身份证和上次的病历本，提前十五分钟到一楼大厅自助机或窗口取号候诊。",
    ),
    EvalSample(
        "faq_02",
        "long_faq",
        "faq",
        "门诊取号时间是上午08:05到11:30，下午13:30到16:30，请在3号诊室门口候诊。",
    ),
    EvalSample(
        "faq_03",
        "long_faq",
        "faq",
        "如果您没带实体医保卡，可以在手机上打开国家医保电子凭证二维码，在收费窗口或自助机扫码签到。",
    ),
    EvalSample(
        "faq_04",
        "long_faq",
        "faq",
        "抽血化验项目一般需要空腹八小时以上，建议早上八点前先到检验科窗口采血，之后再按预约时段去诊室复诊。",
    ),
    EvalSample(
        "faq_05",
        "long_faq",
        "faq_resume_confirm",
        "一楼大厅东侧设有无障碍电梯直达各楼层诊区。我们继续刚才的登记，康复科张医生，12月5日上午，对吗？",
        speech_hints={
            "rate": "slow",
            "key_fields": [
                {"field": "department_doctor", "spoken_text": "康复科张医生"},
                {"field": "date_time", "spoken_text": "12月5日上午"},
            ],
        },
    ),
]

AISHELL3_PUBLIC_SAMPLES: List[EvalSample] = [
    EvalSample("aishell_01", "aishell3_public", "faq", "今天上午天气晴朗，微风习习，适合老人出门散步。"),
    EvalSample("aishell_02", "aishell3_public", "faq", "请保持室内空气流通，注意早晚添衣保暖。"),
    EvalSample("aishell_03", "aishell3_public", "faq", "每天按时测量血压并记录数值，复诊时方便医生参考。"),
    EvalSample("aishell_04", "aishell3_public", "faq", "药瓶上的说明书字比较小，可以请家人帮忙核对每日用量。"),
    EvalSample("aishell_05", "aishell3_public", "faq", "医院大厅有志愿服务台，需要帮助时可以随时询问工作人员。"),
    EvalSample("aishell_06", "aishell3_public", "faq", "乘车前来就诊请留意下车站点，避免在路口停留太久。"),
    EvalSample("aishell_07", "aishell3_public", "faq", "饮食尽量清淡少盐，多喝温水有助于缓解咽喉干燥。"),
    EvalSample("aishell_08", "aishell3_public", "faq", "如果服药后出现头晕或胃部不适，请及时告诉接诊大夫。"),
    EvalSample("aishell_09", "aishell3_public", "faq", "候诊过程中请坐稳休息，听到叫号广播后再进入诊室。"),
    EvalSample("aishell_10", "aishell3_public", "faq", "检查报告打印完成后请妥善收好，下次复查可以一并带来。"),
]

ALL_DATASETS: Dict[str, List[EvalSample]] = {
    "short_followup": SHORT_FOLLOWUP_SAMPLES,
    "multi_field_confirm": MULTI_FIELD_CONFIRM_SAMPLES,
    "long_faq": LONG_FAQ_SAMPLES,
    "aishell3_public": AISHELL3_PUBLIC_SAMPLES,
}
