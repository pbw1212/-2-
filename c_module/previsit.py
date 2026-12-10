"""Extract patient-reported fields for the offline pre-visit draft."""

from dataclasses import dataclass
import re


PROMPTS = {
    "chief_complaint": "请问您这次主要哪里不舒服？",
    "duration": "这个情况持续多久了？",
    "current_medication": "请问这次有用药，或者最近有换药吗？不知道可以跳过。",
}
LABELS = {
    "chief_complaint": "主要不适",
    "body_site": "部位",
    "onset": "起始时间",
    "duration": "持续时间",
    "triggers": "诱因",
    "associated_symptoms": "其他不适",
    "current_medication": "用药情况",
    "medication_change": "近期用药变化",
    "acoustic_events": "本人确认的声音",
}
OPTIONAL_FIELDS = ("medication_change", "acoustic_events")
SYMPTOM = re.compile(
    r"咳嗽|咳得厉害|咳个不停|气短|喘不上气|发烧|发热|头晕|头痛|头疼|心慌|胸闷|胸痛|胸口疼|恶心|呕吐|"
    r"肚子疼|肚子痛|腹痛|腹泻|乏力|没力气|流鼻涕|喉咙痛|嗓子疼|牙龈疼|牙龈肿|牙齿疼|牙疼|牙痛|"
    r"眼睛疼|眼睛痛|眼痛|眼部不适|眼睛痒|皮疹|皮肤瘙痒|皮肤痒|骨科术后复查|骨折复查|关节旧伤复查|"
    r"术后康复训练|训练方案复查"
)
NUMBER = r"[0-9０-９零一二两三四五六七八九十半几]+"
DURATION = re.compile(rf"{NUMBER}(?:个半?|点{NUMBER})?(?:分钟|小时|天|日|周|星期|月|年)")
DRUG = r"阿司匹林|二甲双胍|氨氯地平|布洛芬|[^，。！？、；,.!?;\s]{0,12}(?:药|片|胶囊|颗粒|口服液)"
MEDICATION = re.compile(
    rf"(?:没(?:有)?|不)(?:在)?(?:用药|吃药|服药|换药|停药)|(?:换了药|停了药|在吃药|在用药)|"
    rf"(?:没(?:有)?|未)?(?:吃了?|在吃|服用了?|用了?|换成了?)\s*({DRUG})"
)
CORRECTION = re.compile(r"(?:不是[^，。！？,!?]{0,24}[，,]?)(?:而是|是)|我(?:刚才)?说错了[，,]?(?:是)?|(?:改|更正)(?:成|为)|其实是")
NEGATIVE = re.compile(r"(?:并)?(?:没有|没|不|未|否认)(?:在|感觉到)?$")
MEMORY_GAP = r"(?:不清楚|不知道|记不住|记不得|记不清|没记住|不(?:太)?记得|想不起来|忘了)"
UNKNOWN = re.compile(rf"^(?:我也?|这个|药名(?:字)?)?{MEMORY_GAP}(?:了|了吧)?$")
DURATION_TOPIC = r"(?:(?:有|过了|持续(?:了)?)?(?:多久|多长时间)(?:以前|前)?(?:开始的?)?(?:了)?)"
DURATION_UNKNOWN = re.compile(
    rf"(?:(?:我(?:也|真|实在)?)?{MEMORY_GAP}{DURATION_TOPIC}|"
    rf"(?:具体|大概|到底)?{DURATION_TOPIC}(?:我(?:是)?(?:也|真|实在)?)?{MEMORY_GAP})(?:了|吧|呢|呀|啊)*"
)
MEDICATION_UNKNOWN = re.compile(
    rf"(?:药名(?:字)?|(?:吃|服|用)(?:过|了)?(?:的)?(?:什么|哪种)?药)"
    rf"(?:我(?:也|真)?)?(?:(?:药)?名(?:字)?{MEMORY_GAP}|{MEMORY_GAP}(?:药?名(?:字)?)?)"
)
SKIP = re.compile(r"^(?:这项|这个)?(?:跳过|先不说|不想说|暂时不说)(?:吧|了)?$")
ENDING = " ，。！？、；,.!?;"


@dataclass(frozen=True)
class FieldValue:
    value: str | None
    raw: str
    status: str = "reported"
    source: str = "self_report"


def extract_fields(text: str, expected: str | None = None) -> dict[str, FieldValue]:
    original = text.strip(ENDING)
    if expected in LABELS and (UNKNOWN.fullmatch(original) or SKIP.fullmatch(original)):
        status = "skipped" if SKIP.fullmatch(original) else "unknown"
        return {expected: FieldValue(None, original, status)}
    if expected == "duration" and DURATION_UNKNOWN.fullmatch(original):
        return {expected: FieldValue(None, original, "unknown")}

    correction = list(CORRECTION.finditer(original))
    text = original[correction[-1].end():].strip(ENDING) if correction else original
    fields = {}
    for tag, pattern in (
        ("body_site", r"(?:部位是|疼在|疼的位置是)([^，。！？,!?]+)"),
        ("onset", r"(?:从|是从)([^，。！？,!?]+?)(?:开始|起就)"),
        ("triggers", r"(?:诱因是|每次在)([^，。！？,!?]+)"),
    ):
        match = re.search(pattern, text)
        if match:
            fields[tag] = FieldValue(match[1], match[0])

    symptoms = list(SYMPTOM.finditer(text))
    for match in symptoms:
        prefix = text[:match.start()]
        negative = NEGATIVE.search(prefix)
        start = negative.start() if negative else match.start()
        clause = re.split(r"[，。！？,!?]", prefix)[-1]
        field = "associated_symptoms" if (
            expected == "associated_symptoms" or "伴有" in clause or "伴随" in clause
            or clause.endswith(("还", "也", "还有")) or "chief_complaint" in fields
            or (negative and expected != "chief_complaint")
        ) else "chief_complaint"
        if field not in fields:
            fields[field] = FieldValue(match[0], text[start:match.end()], "denied" if negative else "reported")

    if expected == "associated_symptoms" and text in ("没有", "没有了", "没了", "其他没有"):
        fields[expected] = FieldValue(text, text, "denied")
    if expected == "chief_complaint" and "chief_complaint" not in fields:
        if text and not fields and not DURATION.search(text) and not MEDICATION.search(text):
            fields[expected] = FieldValue(text, text)

    duration = list(DURATION.finditer(text))
    reported_symptom = any(value.status == "reported" for key, value in fields.items() if key in ("chief_complaint", "associated_symptoms"))
    if len(duration) == 1 and (reported_symptom or expected == "duration" or correction or "持续" in text):
        raw = duration[0][0]
        fields["duration"] = FieldValue(raw, raw)

    medication = MEDICATION.search(text)
    unknown_medication = MEDICATION_UNKNOWN.search(text)
    if unknown_medication and (not medication or unknown_medication.start() < medication.end()):
        fields["current_medication"] = FieldValue(None, unknown_medication[0], "unknown")
    elif medication:
        raw = medication[0]
        status = "denied" if raw.startswith(("没", "不")) else "reported"
        if medication[1] and re.search(r"药名|不清楚|不知道|记不清", medication[1]):
            fields["current_medication"] = FieldValue(None, raw, "unknown")
        else:
            fields["current_medication"] = FieldValue(medication[1] or raw, raw, status)
    elif expected == "current_medication" and text in ("没有", "没", "没有过"):
        fields[expected] = FieldValue(text, text, "denied")
    return fields
