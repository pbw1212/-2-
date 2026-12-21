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
# Restrict the gap to a small grammar. Never join arbitrary clauses or drop negation.
SITES = {
    "脑袋": "头", "脑壳": "头", "头部": "头", "头": "头", "牙齿": "牙", "牙": "牙",
    "牙龈": "牙龈", "眼睛": "眼睛", "眼部": "眼睛", "眼": "眼睛", "肚皮": "肚子",
    "肚子": "肚子", "腹部": "腹", "胃": "胃", "喉咙": "喉咙", "嗓子": "嗓子",
    "胸口": "胸口", "胸": "胸", "皮肤": "皮肤", "膝盖": "膝盖", "腰": "腰", "腿": "腿",
    "肩膀": "肩膀", "肩": "肩", "背上": "背", "背": "背", "胳膊": "胳膊", "脖子": "脖子", "脚": "脚",
}
GAP = (rf"(?:(?:这|近|最近|有)?{DURATION.pattern}|最近|现在|今年|这阵子|老是|总是|一直|经常|有时候|"
       r"偶尔|感觉|觉得|就是|有一些|有一点儿?|有点儿?|有些|一点也|特别|非常|挺|很|比较|"
       r"又|也|还|就|啊|呀|呢|的|，|,|[ \t]){0,6}")
BODY_SYMPTOM = re.compile(
    r"(?P<site>" + "|".join(sorted(SITES, key=len, reverse=True)) + r")" + GAP +
    r"(?P<neg>没有|不再|没|不|并不)?(?:怎么|太|觉得|感觉)?"
    r"(?P<feeling>晕乎乎|晕晕的|发晕|晕|隐隐作痛|隐隐疼|疼痛|发疼|发痛|疼|痛|发痒|痒|发闷|闷|不舒服)"
)
OTHER_PERSON = re.compile(r"(?:我(?:的|家)?|俺家?)?(?:老伴儿?|爱人|老婆|丈夫|儿子|女儿|闺女|妈妈|爸爸|母亲|父亲|朋友|家人|孙子|孙女)|旁边的人|别人|他(?:的)?头|她(?:的)?头")
HISTORY = re.compile(r"(?:以前|过去|之前|上次|曾经|原来)(?!.*(?:这次|现在|今天|最近))")
CURRENT_DENIAL = re.compile(r"(?:了)?[，,。 ]*(?:但|不过)?(?:现在|这次|今天|目前)(?:已经|就)?(?:没[有再]*|不再?)(?:疼|痛|晕|咳嗽|痒|闷|了|有)了?")
TRIGGER = re.compile(r"(?:一(?:从[^，。！？,!?]{0,8})?(?:站起来|起身|撅起来|蹲下|走路|吃东西|活动)|(?:吃东西|起床|走路|活动)(?:的时候|时))(?=就|更|会|[，,])")


def _symptoms(text):
    """Yield evidence spans and normalized labels, preserving existing exact matches."""
    occupied = []
    for m in BODY_SYMPTOM.finditer(text):
        site = SITES[m["site"]]
        feeling = m["feeling"].lstrip("发")
        if "晕" in feeling and site != "头":
            continue
        if feeling.endswith(("痛", "疼")):
            feeling = "痛" if site in ("头", "腹") else "疼"
        elif "晕" in feeling:
            feeling = "晕"
        label = site + feeling
        if SYMPTOM.fullmatch(m[0]):
            label = m[0]
        occupied.append((m.start(), m.end(), label, bool(m["neg"])))
    for m in SYMPTOM.finditer(text):
        if not any(start < m.end() and m.start() < end for start, end, *_ in occupied):
            occupied.append((m.start(), m.end(), m[0], False))
    for m in re.finditer(r"晕乎乎|晕晕的|没劲儿?", text):
        if not any(a <= m.start() < b for a, b, *_ in occupied):
            occupied.append((m.start(), m.end(), "乏力" if m[0].startswith("没") else m[0], False))
    return sorted(occupied)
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

    if OTHER_PERSON.search(original) and not re.search(r"[，,。](?:而)?我(?:自己|本人)", original):
        return {}
    original = re.split(r"[，,。](?:而)?我(?:自己|本人)", original)[-1]
    correction = list(CORRECTION.finditer(original))
    text = original[correction[-1].end():].strip(ENDING) if correction else original
    fields = {}
    if correction:
        # “没吃药，刚才说错了，不是两天，是三天” retains the independent answer.
        before = original[:correction[0].start()].strip(ENDING)
        if before and MEDICATION.search(before) and not MEDICATION.search(text):
            fields.update({k: v for k, v in extract_fields(before, expected).items() if k == "current_medication"})
    for tag, pattern in (
        ("body_site", r"(?:部位是|疼在|疼的位置是)([^，。！？,!?]+)"),
        ("onset", r"(?:从|是从)([^，。！？,!?]+?)(?:开始|起就)"),
        ("triggers", r"(?:诱因是|每次在)([^，。！？,!?]+)"),
    ):
        match = re.search(pattern, text)
        if match:
            fields[tag] = FieldValue(match[1], match[0])

    symptoms = _symptoms(text)
    for pos, end, value, internal_negative in symptoms:
        prefix = text[:pos]
        negative = NEGATIVE.search(prefix)
        start = negative.start() if negative else pos
        resolved = CURRENT_DENIAL.match(text[end:])
        if resolved:
            history = HISTORY.search(prefix)
            if history:
                start = history.start()
            end += resolved.end()
        elif HISTORY.search(prefix) and not re.search(r"现在还|这次还|一直到现在", text[end:]):
            continue
        denied = bool(negative or internal_negative or resolved)
        clause = re.split(r"[，。！？,!?]", prefix)[-1]
        field = "associated_symptoms" if (
            expected == "associated_symptoms" or "伴有" in clause or "伴随" in clause
            or clause.endswith(("还", "也", "还有")) or "chief_complaint" in fields
            or (denied and expected != "chief_complaint")
        ) else "chief_complaint"
        if field not in fields:
            fields[field] = FieldValue(value, text[start:end], "denied" if denied else "reported")

    if symptoms and "triggers" not in fields and (trigger := TRIGGER.search(text)):
        fields["triggers"] = FieldValue(trigger[0], trigger[0])

    if expected == "associated_symptoms" and text in ("没有", "没有了", "没了", "其他没有"):
        fields[expected] = FieldValue(text, text, "denied")
    if expected == "chief_complaint" and "chief_complaint" not in fields:
        if (text and not fields and not symptoms and not DURATION.search(text) and not MEDICATION.search(text)
                and not re.fullmatch("是|对|好|好的|嗯|同意|确认|没有|否|不用了|不用|继续|不需要", text)):
            fields[expected] = FieldValue(text, text)

    duration = list(DURATION.finditer(text))
    reported_symptom = any(value.status == "reported" for key, value in fields.items() if key in ("chief_complaint", "associated_symptoms"))
    if len(duration) == 1 and (reported_symptom or expected == "duration" or correction or "持续" in text):
        raw = duration[0][0]
        fields["duration"] = FieldValue(raw, raw)
    elif reported_symptom and not duration and re.search(MEMORY_GAP, text) and re.search("多久|多长时间", text):
        fields["duration"] = FieldValue(None, text, "unknown")
    elif len(duration) == 2 and len(symptoms) == 2 and "associated_symptoms" in fields and (
        symptoms[0][1] <= duration[0].start() < symptoms[1][0] and symptoms[1][1] <= duration[1].start()
    ):
        fields["duration"] = FieldValue(duration[0][0], duration[0][0])
        other = fields["associated_symptoms"]
        fields["associated_symptoms"] = FieldValue(
            other.value + duration[1][0], text[symptoms[1][0]:duration[1].end()], other.status,
        )

    medication = MEDICATION.search(text)
    unknown_medication = MEDICATION_UNKNOWN.search(text)
    # ASR often joins "没吃药" and "不知道挂哪个科" without punctuation.
    # Keep an explicit denial when the uncertainty concerns the next task.
    routing_gap = (medication and unknown_medication
                   and medication[0].startswith(("没", "不", "未"))
                   and re.match(r"(?:自己|这次|到底|应该|该|要|得|去|看|选|找|能|怎么|可以)*"
                                r"(?:挂|哪(?:个|一|家)?(?:科|医院|医生)|什么科)",
                                text[unknown_medication.end():]))
    if unknown_medication and not routing_gap and (not medication or unknown_medication.start() < medication.end()):
        fields["current_medication"] = FieldValue(None, unknown_medication[0], "unknown")
    elif medication:
        raw = medication[0]
        status = "denied" if raw.startswith(("没", "不", "未")) else "reported"
        if medication[1] and re.search(r"药名|不清楚|不知道|记不清", medication[1]):
            fields["current_medication"] = FieldValue(None, raw, "unknown")
        else:
            fields["current_medication"] = FieldValue(medication[1] or raw, raw, status)
    elif expected == "current_medication" and text in ("没有", "没", "没有过"):
        fields[expected] = FieldValue(text, text, "denied")
    return fields
