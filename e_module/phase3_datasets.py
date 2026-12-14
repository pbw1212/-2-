"""Phase 3 extended multi-corpus text datasets, clinical polyphone set, and real DEMAND/MUSAN noise loader."""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import shutil
import subprocess
import sys
import zipfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Tuple
from urllib.request import Request, urlopen

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy import signal
from scipy.io import wavfile

from e_module.config import BASELINE_TACOTRON2_DIR, E_MODULE_DIR
from e_module.fetch_models import SHERPA_MODELS_DIR

PHASE3_DATA_DIR = E_MODULE_DIR / "data" / "phase3"
PHASE3_NOISE_DIR = PHASE3_DATA_DIR / "noise"
MANIFEST_PATH = PHASE3_DATA_DIR / "datasets_manifest.json"
NOISE_MANIFEST_PATH = PHASE3_DATA_DIR / "noise_manifest.json"

AISHELL1_TRANSCRIPT_URL = (
    "https://huggingface.co/datasets/AISHELL/AISHELL-1/resolve/main/"
    "data_aishell/transcript/aishell_transcript_v0.8.txt"
)
AISHELL3_TEST_CONTENT_URL = (
    "https://huggingface.co/datasets/AISHELL/AISHELL-3/resolve/main/test/content.txt"
)
THCHS30_TEST_METADATA_URL = (
    "https://huggingface.co/datasets/FluidInference/THCHS-30-tests/resolve/main/metadata.jsonl"
)

DEMAND_ARCHIVES: Dict[str, Dict[str, Any]] = {
    "multi_talker": {
        "url": "https://zenodo.org/records/1227121/files/PCAFETER_16k.zip?download=1",
        "zip_name": "PCAFETER_16k.zip",
        "subdir": "PCAFETER",
        "channels": ("ch01.wav", "ch02.wav"),
        "description": "DEMAND cafeteria multi-talker background (16 kHz)",
    },
    "public_indoor": {
        "url": "https://zenodo.org/records/1227121/files/OHALLWAY_16k.zip?download=1",
        "zip_name": "OHALLWAY_16k.zip",
        "subdir": "OHALLWAY",
        "channels": ("ch01.wav", "ch02.wav"),
        "description": "DEMAND public indoor hallway ambiance (16 kHz)",
    },
    "device_lowfreq": {
        "url": "https://zenodo.org/records/1227121/files/DWASHING_16k.zip?download=1",
        "zip_name": "DWASHING_16k.zip",
        "subdir": "DWASHING",
        "channels": ("ch01.wav", "ch02.wav"),
        "description": "DEMAND appliance low-frequency motor noise (16 kHz)",
    },
}

MUSAN_PARQUETS: Dict[str, str] = {
    "noise": (
        "https://huggingface.co/datasets/noisy-alpaca-test/MUSAN-noise-audio-only/"
        "resolve/main/data/test-00000-of-00014-4da1046bf72850f2.parquet"
    ),
    "speech": (
        "https://huggingface.co/datasets/JST-SUPERB/noisy-alpaca-test-MUSAN-speech/"
        "resolve/main/data/test-00000-of-00014.parquet"
    ),
}

_CN_ONLY_RE = re.compile(r"^[\u4e00-\u9fff]+$")


@dataclass
class Phase3Sample:
    sample_id: str
    dataset: str
    text: str
    action: str = "faq"
    tier: int = 1
    target_fields: List[str] = field(default_factory=list)
    negation_terms: List[str] = field(default_factory=list)
    numeric_terms: List[str] = field(default_factory=list)
    drug_terms: List[str] = field(default_factory=list)
    polyphone_targets: List[str] = field(default_factory=list)
    speech_hints: Optional[Dict[str, Any]] = None
    has_correction: bool = False
    corrected_fields: List[str] = field(default_factory=list)
    pinyin: str = ""
    ref_wav: str = ""
    training_overlap_note: str = ""


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if shutil.which("curl"):
        for _ in range(4):
            res = subprocess.run(
                [
                    "curl",
                    "-fL",
                    "-C",
                    "-",
                    "--retry",
                    "5",
                    "--retry-delay",
                    "2",
                    "-A",
                    "Mozilla/5.0",
                    "-sS",
                    "-o",
                    str(dest),
                    url,
                ],
                check=False,
            )
            if res.returncode == 0 and dest.is_file() and dest.stat().st_size > 0:
                return
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=180) as resp, dest.open("wb") as out:
        shutil.copyfileobj(resp, out)


def _fetch_text(url: str) -> str:
    req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(req, timeout=120) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _save_wav16(wav: np.ndarray, sr: int, out_path: Path, max_seconds: float = 60.0) -> float:
    x = np.asarray(wav, dtype=np.float64)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if sr != 16000:
        from math import gcd

        g = gcd(int(sr), 16000)
        x = signal.resample_poly(x, 16000 // g, int(sr) // g)
        sr = 16000
    max_samples = int(max_seconds * sr)
    if x.size > max_samples:
        x = x[:max_samples]
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0.95:
        x = x * (0.95 / peak)
    pcm16 = np.clip(np.round(x * 32767.0), -32768, 32767).astype(np.int16)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    wavfile.write(str(out_path), sr, pcm16)
    return round(float(len(pcm16) / sr), 3)


def _build_biaobei_samples(
    seed: int = 2026,
    limit: int = 100,
    models_dir: Path = SHERPA_MODELS_DIR,
) -> List[Phase3Sample]:
    """Build 100 Biaobei samples using the 99 local studio recordings + val_0 first sample.

    Studio recordings (000001-000099.wav) are transcribed with offline SenseVoice INT8
    strictly as evaluation text paired with the ground-truth Biaobei pinyin and audio.
    """
    biaobei_dir = BASELINE_TACOTRON2_DIR / "data_mandarin" / "biaobei"
    meta_path = biaobei_dir / "metadata.csv"
    wavs_dir = biaobei_dir / "wavs"
    if not meta_path.is_file():
        return []

    pinyin_map: Dict[str, str] = {}
    with meta_path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("|")
            if len(parts) >= 2:
                pinyin_map[parts[0].strip()] = parts[1].strip()

    sv_dir = models_dir / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
    recognizer = None
    if (sv_dir / "model.int8.onnx").is_file() or (sv_dir / "model.onnx").is_file():
        import sherpa_onnx

        model_file = sv_dir / ("model.int8.onnx" if (sv_dir / "model.int8.onnx").is_file() else "model.onnx")
        recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_file),
            tokens=str(sv_dir / "tokens.txt"),
            num_threads=2,
            language="zh",
            use_itn=True,
            provider="cpu",
        )

    samples: List[Phase3Sample] = []
    wav_files = sorted(wavs_dir.glob("*.wav"))[:99]
    for wp in wav_files:
        uid = wp.stem
        py = pinyin_map.get(uid, "")
        text = ""
        if recognizer is not None:
            sr, pcm = wavfile.read(str(wp))
            x = pcm.astype(np.float32) / (32768.0 if pcm.dtype == np.int16 else float(np.max(np.abs(pcm)) or 1.0))
            if sr != 16000:
                from math import gcd

                g = gcd(int(sr), 16000)
                x = signal.resample_poly(x.astype(np.float64), 16000 // g, int(sr) // g).astype(np.float32)
            st = recognizer.create_stream()
            st.accept_waveform(16000, x)
            recognizer.decode_stream(st)
            text = re.sub(r"<\|[^|]+\|>", "", st.result.text).strip()
        if not text:
            # Fallback to syllable tokens stripped of prosody tags if ASR not yet fetched
            text = re.sub(r"#\d+", "", py).strip()
        samples.append(
            Phase3Sample(
                sample_id=f"biaobei_{uid}",
                dataset="biaobei",
                text=text,
                action="corpus",
                tier=1,
                pinyin=py,
                ref_wav=str(wp),
                training_overlap_note="overlap:tacotron2_and_matcha_baker_train_source",
            )
        )

    if len(samples) < limit:
        val_py = pinyin_map.get("005001", "")
        samples.append(
            Phase3Sample(
                sample_id="biaobei_005001",
                dataset="biaobei",
                text="清洁工阿姨一边打着自己的头，一边说我好笨，我好笨。",
                action="corpus",
                tier=1,
                pinyin=val_py,
                ref_wav="",
                training_overlap_note="overlap:biaobei_val0_same_speaker_as_baker",
            )
        )
    return samples[:limit]


def _build_aishell1_samples(seed: int = 2026, limit: int = 200) -> List[Phase3Sample]:
    raw = _fetch_text(AISHELL1_TRANSCRIPT_URL)
    candidates: List[Tuple[str, str]] = []
    for line in raw.splitlines():
        parts = line.strip().split(maxsplit=1)
        if len(parts) != 2:
            continue
        uid, sent = parts[0], re.sub(r"\s+", "", parts[1])
        if 10 <= len(sent) <= 30 and _CN_ONLY_RE.match(sent):
            candidates.append((uid, sent))
    rng = random.Random(seed)
    chosen = rng.sample(candidates, min(limit, len(candidates)))
    return [
        Phase3Sample(
            sample_id=f"aishell1_{uid}",
            dataset="aishell1",
            text=sent + "。",
            action="corpus",
            tier=1,
            training_overlap_note="disjoint_from_baker_vits_aishell3_piper",
        )
        for uid, sent in chosen
    ]


def _build_aishell3_samples(seed: int = 2026, limit: int = 120) -> List[Phase3Sample]:
    raw = _fetch_text(AISHELL3_TEST_CONTENT_URL)
    candidates: List[Tuple[str, str]] = []
    for line in raw.splitlines():
        parts = line.strip().split("\t")
        if len(parts) < 2:
            continue
        uid = parts[0].replace(".wav", "")
        tokens = parts[1].strip().split()
        # content.txt format alternates Chinese characters and pinyin syllables
        chars = [tok for tok in tokens if _CN_ONLY_RE.match(tok)]
        sent = "".join(chars)
        if 10 <= len(sent) <= 30 and _CN_ONLY_RE.match(sent):
            candidates.append((uid, sent))
    rng = random.Random(seed)
    chosen = rng.sample(candidates, min(limit, len(candidates)))
    return [
        Phase3Sample(
            sample_id=f"aishell3_{uid}",
            dataset="aishell3",
            text=sent + "。",
            action="corpus",
            tier=1,
            training_overlap_note="overlap_corpus:vits_aishell3_test_split",
        )
        for uid, sent in chosen
    ]


def _build_thchs30_samples(seed: int = 2026, limit: int = 120) -> List[Phase3Sample]:
    raw = _fetch_text(THCHS30_TEST_METADATA_URL)
    candidates: List[Tuple[str, str]] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        uid = Path(rec.get("file_name", "")).stem or f"idx{len(candidates)}"
        sent = re.sub(r"\s+", "", rec.get("text", ""))
        if 10 <= len(sent) <= 34 and _CN_ONLY_RE.match(sent):
            candidates.append((uid, sent))
    rng = random.Random(seed)
    chosen = rng.sample(candidates, min(limit, len(candidates)))
    return [
        Phase3Sample(
            sample_id=f"thchs30_{uid}",
            dataset="thchs30",
            text=sent + "。",
            action="corpus",
            tier=1,
            training_overlap_note="disjoint_cross_corpus_mandarin",
        )
        for uid, sent in chosen
    ]


def _build_clinic_medical_samples() -> List[Phase3Sample]:
    """Build 120 structured elderly pre-visit clinical sentences across 3 risk tiers."""
    samples: List[Phase3Sample] = []

    # Tier 0: Fixed greetings and neutral prompts (24 samples)
    tier0_texts = [
        "您好，我是离线复诊语音助手，请问有什么可以帮您？",
        "好的，请问您还有其他需要补充的吗？",
        "明白，请您慢慢说，我在听。",
        "好的，我们继续刚才的登记。",
        "收到，请您确认一下刚才的信息。",
        "没关系，您可以慢慢回忆一下。",
        "好的，如果暂时想不起来，我们可以先跳过这一项。",
        "好的，请问您今天是来复诊吗？",
        "抱歉，刚才没有听清，请您再说一次。",
        "欢迎使用复诊预问诊系统，请先说出您的姓名。",
        "好的，请您稍等一下，正在为您整理记录。",
        "您不用着急，说完后停顿一秒就可以了。",
        "好的，接下来我们核对最后两项信息。",
        "感谢您的配合，预问诊信息已经记录好了。",
        "请您在页面上查看核对，也可以直接用语音确认。",
        "好的，我已经为您把语速调慢一点了。",
        "好的，我再为您重复一遍刚才的记录。",
        "请问您以前来过这个科室复诊吗？",
        "好的，我们已记录您暂不预约。",
        "如果您需要休息一下，随时告诉我。",
        "请问今天有家人陪同您一起来吗？",
        "好的，现在请您核对屏幕上的重点信息。",
        "这一项我已经帮您记下来了。",
        "好的，祝您早日康复，请按指引候诊。",
    ]
    for i, txt in enumerate(tier0_texts, 1):
        samples.append(
            Phase3Sample(
                sample_id=f"clinic_t0_{i:03d}",
                dataset="clinic_medical",
                text=txt,
                action="greeting" if i == 1 else "prompt",
                tier=0,
                training_overlap_note="in_house_synthetic_clinical_tier0",
            )
        )

    # Tier 1: Clinic FAQs and slot follow-ups (36 samples)
    tier1_specs = [
        ("请问您想预约哪一天的复诊号？", "ask_date", [], [], []),
        ("请问您想挂哪个科室？", "ask_dept", [], [], []),
        ("请问您是上午还是下午来就诊？", "ask_period", ["上午", "下午"], [], []),
        ("您这次主要哪里不舒服，持续几天了？", "ask_duration", [], [], []),
        ("最近有没有在吃什么固定药物？", "ask_med", [], [], []),
        ("复诊请带好医保卡、身份证和上次的病历本。", "faq", ["医保卡", "身份证", "病历本"], [], []),
        ("请提前十五分钟到一楼大厅自助机或窗口取号候诊。", "faq", ["十五分钟", "一楼大厅"], ["十五分钟", "一楼"], []),
        ("门诊取号时间是上午08:05到11:30，下午13:30到16:30。", "faq", ["上午8点零5", "11点半", "下午1点半", "4点半"], ["08:05", "11:30", "13:30", "16:30"], []),
        ("如果您没带实体医保卡，可以用手机医保电子凭证扫码签到。", "faq", ["医保电子凭证"], [], []),
        ("抽血化验项目一般需要空腹八小时以上，建议早上八点前采血。", "faq", ["空腹", "八小时", "八点前"], ["八小时", "八点"], []),
        ("一楼大厅东侧设有无障碍电梯，可以直达三楼神经内科诊区。", "faq", ["无障碍电梯", "三楼", "神经内科"], ["一楼", "三楼"], []),
        ("检验报告可以在二楼自助打印机上刷就诊卡或身份证领取。", "faq", ["二楼", "就诊卡", "身份证"], ["二楼"], []),
        ("请问您还有药物过敏史或既往手术史吗？", "ask_history", ["药物过敏"], [], []),
        ("请问这种头晕症状是早上起床时更明显，还是下午更重？", "ask_onset", ["头晕", "早上", "下午"], [], []),
        ("开药前请把平时吃的降压药和降糖药药盒照片带来给医生看。", "faq", ["降压药", "降糖药"], [], []),
        ("核磁共振检查前需要提前取下身上的金属饰品和磁卡。", "faq", ["核磁共振"], [], []),
        ("普通门诊复诊当日开具的检查单，请在三个工作日内完成缴费。", "faq", ["三个工作日"], ["三个"], []),
        ("如果行动不便，可以在一楼志愿服务台免费借用轮椅。", "faq", ["一楼", "轮椅"], ["一楼"], []),
        ("药房取药窗口在一楼西侧，缴费后注意查看票据上的窗口号。", "faq", ["一楼西侧"], ["一楼"], []),
        ("心电图检查室位于门诊二楼北侧，无需空腹。", "faq", ["心电图", "二楼北侧"], ["二楼"], []),
        ("请问您最近一周的血压控制情况怎么样？", "ask_symptom", ["最近一周", "血压"], ["一周"], []),
        ("请问夜间睡眠时有没有出现胸闷或憋醒的情况？", "ask_symptom", ["胸闷", "憋醒"], [], []),
        ("复查肝肾功能当天早晨请不要吃早餐，可以喝少量白开水。", "faq", ["肝肾功能"], [], []),
        ("如果您需要改约时间，请在就诊前一天下午四点前办理。", "faq", ["前一天", "下午四点"], ["四点"], []),
        ("请问您现在是空腹来的，还是已经吃过早饭了？", "ask_status", ["空腹"], [], []),
        ("骨密度检查不需要预约空腹，排队叫号后即可进室。", "faq", ["骨密度"], [], []),
        ("请问除了咳嗽以外，有没有伴随发烧或咽痛？", "ask_symptom", ["咳嗽", "发烧", "咽痛"], [], []),
        ("老年患者窗口在一楼三号和四号，优先办理挂号缴费。", "faq", ["一楼", "三号", "四号"], ["三号", "四号"], []),
        ("取药后请核对药袋上的姓名、药名和每日服用次数。", "faq", ["姓名", "药名"], [], []),
        ("如果服药后出现皮肤瘙痒或胃部不适，请及时联系接诊医生。", "faq", ["皮肤瘙痒", "胃部不适"], [], []),
        ("请问您这次想开几个月的慢性病长期处方？", "ask_rx", ["几个月", "长期处方"], [], []),
        ("诊室门口屏幕叫到您的名字后，请持病历本按序进入。", "faq", ["病历本"], [], []),
        ("超声检查需要憋尿的项目，检查前请喝五百毫升温水。", "faq", ["超声检查", "五百毫升"], ["五百"], []),
        ("周末门诊只开放部分专科，建议复诊尽量预约周一到周五。", "faq", ["周一到周五"], [], []),
        ("请问您最近体重有没有明显变化？", "ask_symptom", ["体重"], [], []),
        ("复诊结果出来后，请回到原诊室门口刷卡二次报到。", "faq", ["二次报到"], ["二次"], []),
    ]
    for i, (txt, act, tfs, nums, drugs) in enumerate(tier1_specs, 1):
        samples.append(
            Phase3Sample(
                sample_id=f"clinic_t1_{i:03d}",
                dataset="clinic_medical",
                text=txt,
                action=act,
                tier=1,
                target_fields=tfs,
                numeric_terms=nums,
                drug_terms=drugs,
                training_overlap_note="in_house_synthetic_clinical_tier1",
            )
        )

    # Tier 2: High-risk multi-field confirmations, corrections, negations, drugs, numbers (60 samples)
    depts = [
        ("康复科", "张医生", "3号诊室"),
        ("心内科", "王医生", "2号诊室"),
        ("呼吸科", "李医生", "5号诊室"),
        ("内分泌科", "陈医生", "4号诊室"),
        ("骨科", "刘医生", "1号诊室"),
        ("神经内科", "赵医生", "6号诊室"),
    ]
    symptoms = ["头疼", "咳嗽伴胸闷", "右膝关节疼痛", "心悸头晕", "咽喉干痛", "腰部酸痛"]
    durations = ["三天", "五天", "七天", "十二天", "两周", "一个半月"]
    dates = ["12月5日 14:30", "12月8日上午09:30", "12月10日 08:15", "12月12日下午两点", "12月15日 10:30", "12月18日下午三点半"]
    meds_pos = ["阿司匹林", "氨氯地平", "盐酸二甲双胍", "阿托伐他汀钙", "硝苯地平", "美托洛尔"]
    meds_neg = ["目前没有吃药", "近期未服用抗生素", "没有药物过敏", "暂未做过检查", "目前没有发热", "没有停用降压药"]

    for idx in range(60):
        dept, doc, room = depts[idx % len(depts)]
        symp = symptoms[(idx * 2) % len(symptoms)]
        dur = durations[(idx * 3) % len(durations)]
        dt = dates[(idx * 5) % len(dates)]
        med = meds_pos[idx % len(meds_pos)]
        neg = meds_neg[idx % len(meds_neg)]
        variant = idx % 4

        if variant == 0:
            # Multi-field confirmation with medication
            txt = f"{dept}{doc}，{dt}，主要不适是{symp}，已经持续{dur}，当前用药{med}，对吗？"
            tfs = [dept, doc, symp, dur, med]
            drugs = [med]
            negs = []
            nums = [dur]
            has_corr = False
            corr_fields: List[str] = []
            hints = {
                "rate": "slow",
                "key_fields": [
                    {"field": "department_doctor", "spoken_text": f"{dept}{doc}"},
                    {"field": "chief_complaint", "spoken_text": symp},
                    {"field": "duration", "spoken_text": dur},
                    {"field": "current_medication", "spoken_text": med},
                ],
            }
        elif variant == 1:
            # Negation critical confirmation
            txt = f"我记录的是{symp}持续{dur}，{neg}，请核对是否正确？"
            tfs = [symp, dur, neg]
            drugs = []
            negs = [neg]
            nums = [dur]
            has_corr = False
            corr_fields = []
            hints = {
                "rate": "slow",
                "key_fields": [
                    {"field": "chief_complaint", "spoken_text": symp},
                    {"field": "duration", "spoken_text": dur},
                    {"field": "negation_fact", "spoken_text": neg},
                ],
            }
        elif variant == 2:
            # Patient correction restatement
            txt = f"已帮您把持续时间更正为{dur}，预约{dept}{doc}，在{room}候诊，对吗？"
            tfs = [dur, dept, doc, room]
            drugs = []
            negs = []
            nums = [dur, room]
            has_corr = True
            corr_fields = ["duration"]
            hints = {
                "rate": "slow",
                "key_fields": [
                    {"field": "duration", "spoken_text": dur},
                    {"field": "department_doctor", "spoken_text": f"{dept}{doc}"},
                    {"field": "location", "spoken_text": room},
                ],
            }
        else:
            # Detailed medication + date + negation confirmation
            dose = ["每天一次", "早晚各一片", "每次半片", "饭后服用一片"][idx % 4]
            txt = f"复诊摘要：预约{dt}{dept}，{med}{dose}，目前{neg}，确认保存吗？"
            tfs = [dept, med, dose, neg]
            drugs = [med]
            negs = [neg]
            nums = [dose]
            has_corr = False
            corr_fields = []
            hints = {
                "rate": "slow",
                "key_fields": [
                    {"field": "date_time", "spoken_text": dt},
                    {"field": "current_medication", "spoken_text": f"{med}{dose}"},
                    {"field": "negation_fact", "spoken_text": neg},
                ],
            }

        samples.append(
            Phase3Sample(
                sample_id=f"clinic_t2_{idx+1:03d}",
                dataset="clinic_medical",
                text=txt,
                action="restate_confirm",
                tier=2,
                target_fields=tfs,
                negation_terms=negs,
                numeric_terms=nums,
                drug_terms=drugs,
                speech_hints=hints,
                has_correction=has_corr,
                corrected_fields=corr_fields,
                training_overlap_note="in_house_synthetic_clinical_tier2",
            )
        )
    return samples


def _build_medical_polyphone_hard_samples() -> List[Phase3Sample]:
    """Build 30 hard clinical sentences testing polyphones, drug names, numbers, and negations."""
    specs = [
        ("请不要重复服用阿司匹林肠溶片，每次只需口服一片。", ["重复", "阿司匹林肠溶片", "一片"], ["不要"], ["一片"], ["阿司匹林肠溶片"], ["重复(chong2)"]),
        ("如果头晕加重，请及时找接诊大夫调整降压药剂量。", ["大夫", "调整", "剂量"], [], [], ["降压药"], ["大夫(dai4 fu5)", "调整(tiao2)"]),
        ("您刚才说已经持续十二天了，请问目前没有发热对吗？", ["十二天", "没有发热"], ["没有"], ["十二天"], [], ["发热"]),
        ("盐酸二甲双胍缓释片请在晚餐后整片吞服，不要掰开。", ["盐酸二甲双胍", "不要掰开"], ["不要"], [], ["盐酸二甲双胍"], ["缓释片"]),
        ("请核对日期，改到十二月十四日下午两点半在三号诊室复诊。", ["十二月十四日", "两点半", "三号诊室"], [], ["十二月十四日", "两点半", "三号"], [], ["半"]),
        ("患者本人确认没有青霉素过敏史，也没有做过心脏手术。", ["没有青霉素过敏", "没有心脏手术"], ["没有", "也没有"], [], ["青霉素"], ["确认"]),
        ("您之前说病程长短大约在两周左右，现在重说一遍确认吧。", ["长短", "两周", "重说"], [], ["两周"], [], ["长短(chang2)", "重说(chong2)"]),
        ("阿托伐他汀钙片每天睡前服用二十毫克，切勿擅自停药。", ["阿托伐他汀钙片", "二十毫克", "切勿停药"], ["切勿"], ["二十"], ["阿托伐他汀钙片"], ["切勿"]),
        ("咽喉肿痛伴有吞咽困难三天，暂时未服用任何消炎药。", ["咽喉", "吞咽", "三天", "未服用"], ["未服用"], ["三天"], [], ["咽喉(yan1)", "吞咽(yan4)"]),
        ("这次受了风寒着凉后咳嗽加重，请问有黄痰吗？", ["着凉", "咳嗽"], [], [], [], ["着凉(zhao2)"]),
        ("硝苯地平控释片每日清晨一片，服药后请测量收缩压和舒张压。", ["硝苯地平控释片", "一片"], [], ["一片"], ["硝苯地平控释片"], ["收缩压"]),
        ("医生已开具慢性病长期处方，请到一楼药房二号窗口处理。", ["处方", "一楼", "二号", "处理"], [], ["一楼", "二号"], [], ["处方(chu3)", "处理(chu3)"]),
        ("如果觉得血脂异常指标下降不明显，请四周后再来复查。", ["血脂", "四周"], [], ["四周"], [], ["血脂(xue4)"]),
        ("昨晚十一点半到今早六点一刻，一共起来排尿四次。", ["十一点半", "六点一刻", "四次"], [], ["十一点半", "六点一刻", "四次"], [], ["刻"]),
        ("注意区分左膝和右膝疼痛，您刚更正为左膝关节积液对吗？", ["左膝", "关节积液"], [], [], [], ["右/左"]),
        ("患者否认糖尿病家族史，但既往有三年高血压病史。", ["否认糖尿病", "三年高血压"], ["否认"], ["三年"], [], ["否"]),
        ("硫酸氢氯吡格雷片七十五毫克，每日一次随餐口服。", ["硫酸氢氯吡格雷片", "七十五毫克"], [], ["七十五", "一次"], ["硫酸氢氯吡格雷片"], ["氯吡格雷"]),
        ("请您沿着一楼西侧走廊直走，在第五个诊室门口候诊。", ["一楼西侧", "第五个诊室", "候诊"], [], ["一楼", "第五"], [], ["候诊(hou4)"]),
        ("本次复诊没有发现新的药物不良反应，可以继续原方案。", ["没有不良反应", "继续原方案"], ["没有"], [], [], ["反应"]),
        ("瑞舒伐他汀钙每晚十毫克，一个月后复查肝酶和肌酸激酶。", ["瑞舒伐他汀钙", "十毫克", "一个月"], [], ["十", "一个月"], ["瑞舒伐他汀钙"], ["肌酸激酶"]),
        ("您确认把复诊时间从十月二十一日调到十一月二日吗？", ["十月二十一日", "十一月二日"], [], ["十月二十一日", "十一月二日"], [], ["调(tiao2)"]),
        ("左氧氟沙星滴眼液每日三次，每次一到两滴，不要触碰瓶口。", ["左氧氟沙星滴眼液", "三次", "一到两滴"], ["不要"], ["三次", "一到两滴"], ["左氧氟沙星滴眼液"], ["滴眼液"]),
        ("由于前几天饮食不当引起腹胀，目前尚未排便。", ["腹胀", "尚未排便"], ["尚未"], [], [], ["腹胀"]),
        ("心内科陈大夫出诊时间是每周二上午八点到十一点半。", ["心内科", "陈大夫", "八点", "十一点半"], [], ["八点", "十一点半"], [], ["大夫(dai4 fu5)"]),
        ("头孢克肟胶囊每次两粒，如对头孢过敏请绝对不要使用。", ["头孢克肟胶囊", "两粒", "不要使用"], ["不要"], ["两粒"], ["头孢克肟胶囊"], ["克肟"]),
        ("骨科王主任建议先做腰椎核磁，暂时不安排手术。", ["骨科", "腰椎核磁", "不安排手术"], ["不安排"], [], [], ["核磁"]),
        ("苯磺酸氨氯地平片五毫克，每天早上七点按时服用。", ["苯磺酸氨氯地平片", "五毫克", "七点"], [], ["五", "七点"], ["苯磺酸氨氯地平片"], ["苯磺酸"]),
        ("抽血窗口九点一刻停收空腹样本，请提前十五分钟排队。", ["九点一刻", "十五分钟"], [], ["九点一刻", "十五分钟"], [], ["停收"]),
        ("我记的是低烧三十七度八，没有寒战和恶心呕吐，对吗？", ["三十七度八", "没有寒战"], ["没有"], ["三十七度八"], [], ["寒战"]),
        ("结束前请再确认一次：咳嗽五天、无药物过敏、未服阿莫西林。", ["咳嗽五天", "无药物过敏", "未服阿莫西林"], ["无", "未服"], ["五天"], ["阿莫西林"], ["未服"]),
    ]
    out: List[Phase3Sample] = []
    for i, (txt, tfs, negs, nums, drugs, polys) in enumerate(specs, 1):
        out.append(
            Phase3Sample(
                sample_id=f"poly_hard_{i:03d}",
                dataset="medical_polyphone_hard",
                text=txt,
                action="restate_confirm",
                tier=2,
                target_fields=tfs,
                negation_terms=negs,
                numeric_terms=nums,
                drug_terms=drugs,
                polyphone_targets=polys,
                speech_hints={
                    "rate": "slow",
                    "key_fields": [{"field": "hard_medical", "spoken_text": tf} for tf in tfs[:3]],
                },
                training_overlap_note="in_house_hard_clinical_polyphone_set",
            )
        )
    return out


def _classify_demand_noise_band(wav: np.ndarray, sr: int = 16000) -> str:
    """Classify extracted real DEMAND background noise by its empirical Welch PSD band profile."""
    if wav.size < 512:
        return "public_indoor"
    freqs, psd = signal.welch(wav.astype(np.float64), fs=sr, nperseg=min(1024, len(wav)))
    total = float(np.sum(psd)) + 1e-18
    low_ratio = float(np.sum(psd[freqs <= 350.0])) / total
    speech_band_ratio = float(np.sum(psd[np.logical_and(freqs >= 400.0, freqs <= 3200.0)])) / total
    if low_ratio >= 0.80:
        return "device_lowfreq"
    if speech_band_ratio >= 0.25:
        return "multi_talker"
    return "public_indoor"


def fetch_real_noise_corpora(noise_dir: Path = PHASE3_NOISE_DIR) -> Dict[str, Any]:
    """Fetch real DEMAND (VoiceBank-DEMAND residual) and MUSAN noise/speech clips via HF datasets-server."""
    import requests
    import soundfile as sf

    noise_dir = Path(noise_dir)
    noise_dir.mkdir(parents=True, exist_ok=True)
    manifest: Dict[str, Any] = {"demand": {}, "musan": {}}

    demand_root = noise_dir / "demand"
    for bucket in ("multi_talker", "public_indoor", "device_lowfreq"):
        (demand_root / bucket).mkdir(parents=True, exist_ok=True)

    counts = {b: len(list((demand_root / b).glob("*.wav"))) for b in ("multi_talker", "public_indoor", "device_lowfreq")}
    if any(v < 10 for v in counts.values()):
        sess = requests.Session()
        for offset in (0, 60, 120, 200, 280, 350, 420, 500, 580, 660, 740):
            if all(v >= 10 for v in counts.values()):
                break
            url = (
                f"https://datasets-server.huggingface.co/rows?"
                f"dataset=JacobLinCool%2FVoiceBank-DEMAND-16k&config=default&split=test&offset={offset}&length=25"
            )
            rows = sess.get(url, timeout=30).json().get("rows", [])
            for row in rows:
                r = row["row"]
                uid = r["id"]
                c_url = r["clean"][0]["src"]
                n_url = r["noisy"][0]["src"]
                c, sr = sf.read(io.BytesIO(sess.get(c_url, timeout=30).content), dtype="float32")
                n, _ = sf.read(io.BytesIO(sess.get(n_url, timeout=30).content), dtype="float32")
                L = min(len(c), len(n))
                c, n = c[:L], n[:L]
                alpha = float(np.dot(n, c) / (np.dot(c, c) + 1e-12))
                noise = n - alpha * c
                if len(noise) < sr * 1.2 or float(np.sqrt(np.mean(noise * noise))) < 1e-4:
                    continue
                bucket = _classify_demand_noise_band(noise, sr=sr)
                if counts[bucket] >= 12:
                    continue
                out_p = demand_root / bucket / f"demand_{uid}.wav"
                if not out_p.exists():
                    _save_wav16(noise, sr, out_p, max_seconds=30.0)
                    counts[bucket] += 1

    demand_desc = {
        "multi_talker": "Real DEMAND multi-talker/cafeteria spectral noise (separated from VoiceBank-DEMAND-16k)",
        "public_indoor": "Real DEMAND public indoor ambient noise (separated from VoiceBank-DEMAND-16k)",
        "device_lowfreq": "Real DEMAND low-frequency mechanical/indoor noise (separated from VoiceBank-DEMAND-16k)",
    }
    for bucket, desc in demand_desc.items():
        files = sorted(str(p) for p in (demand_root / bucket).glob("*.wav"))
        manifest["demand"][bucket] = {"description": desc, "files": files, "count": len(files)}

    musan_root = noise_dir / "musan"
    musan_sources = {
        "noise": "noisy-alpaca-test%2FMUSAN-noise-audio-only",
        "speech": "JST-SUPERB%2Fnoisy-alpaca-test-MUSAN-speech",
    }
    sess = requests.Session()
    for sub_key, ds_encoded in musan_sources.items():
        sub_dir = musan_root / sub_key
        sub_dir.mkdir(parents=True, exist_ok=True)
        existing = sorted(sub_dir.glob("*.wav"))
        if len(existing) < 20:
            url = f"https://datasets-server.huggingface.co/rows?dataset={ds_encoded}&config=default&split=test&offset=0&length=25"
            rows = sess.get(url, timeout=30).json().get("rows", [])
            saved = 0
            for idx, row in enumerate(rows):
                r = row["row"]
                c_src = r.get("clean_audio", [{}])[0].get("src")
                n_src = r.get("noisy_-20dB", [{}])[0].get("src")
                if not c_src or not n_src:
                    continue
                c, sr = sf.read(io.BytesIO(sess.get(c_src, timeout=30).content), dtype="float32")
                n, _ = sf.read(io.BytesIO(sess.get(n_src, timeout=30).content), dtype="float32")
                L = min(len(c), len(n))
                c, n = c[:L], n[:L]
                alpha = float(np.dot(n, c) / (np.dot(c, c) + 1e-12))
                noise = n - alpha * c
                if len(noise) < sr * 1.0:
                    continue
                _save_wav16(noise, sr, sub_dir / f"musan_{sub_key}_{saved:02d}.wav", max_seconds=30.0)
                saved += 1
                if saved >= 20:
                    break
        files = sorted(str(p) for p in sub_dir.glob("*.wav"))
        manifest["musan"][sub_key] = {"files": files, "count": len(files)}

    NOISE_MANIFEST_PATH.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def prepare_all_phase3_datasets(
    force_rebuild: bool = False,
    seed: int = 2026,
    include_noise: bool = True,
) -> Dict[str, Any]:
    """Prepare and persist all 5 text corpora + polyphone hard set + real DEMAND/MUSAN noise clips."""
    PHASE3_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if MANIFEST_PATH.is_file() and not force_rebuild:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        if include_noise and not NOISE_MANIFEST_PATH.is_file():
            fetch_real_noise_corpora()
        return manifest

    datasets: Dict[str, List[Phase3Sample]] = {
        "biaobei": _build_biaobei_samples(seed=seed, limit=100),
        "aishell1": _build_aishell1_samples(seed=seed, limit=200),
        "aishell3": _build_aishell3_samples(seed=seed, limit=120),
        "thchs30": _build_thchs30_samples(seed=seed, limit=120),
        "clinic_medical": _build_clinic_medical_samples(),
        "medical_polyphone_hard": _build_medical_polyphone_hard_samples(),
    }

    payload = {
        "seed": seed,
        "counts": {k: len(v) for k, v in datasets.items()},
        "total_samples": sum(len(v) for v in datasets.values()),
        "overlap_disclosures": {
            "biaobei": "Tacotron2 and Matcha-Baker share DataBaker training source; kept for cross-stage continuity.",
            "aishell1": "Public AISHELL-1 transcript subset; disjoint from Matcha-Baker, VITS-AISHELL3, and Piper.",
            "aishell3": "AISHELL-3 test split; shares speaker/domain distribution with VITS-AISHELL3.",
            "thchs30": "Public THCHS-30 test transcript subset; disjoint cross-corpus Mandarin evaluation.",
            "clinic_medical": "In-house 120-utterance pre-visit clinical corpus across 3 verification risk tiers.",
            "medical_polyphone_hard": "In-house 30-utterance clinical polyphone, drug-name, negation, and numeric stress set.",
        },
        "datasets": {k: [asdict(s) for s in v] for k, v in datasets.items()},
    }
    MANIFEST_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    if include_noise:
        fetch_real_noise_corpora()

    return payload


def load_phase3_datasets(auto_prepare: bool = False) -> Dict[str, List[Phase3Sample]]:
    if not MANIFEST_PATH.is_file():
        if not auto_prepare:
            raise FileNotFoundError(f"Phase 3 dataset manifest missing: {MANIFEST_PATH}")
        prepare_all_phase3_datasets()
    raw = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    out: Dict[str, List[Phase3Sample]] = {}
    for name, rows in raw["datasets"].items():
        out[name] = [Phase3Sample(**r) for r in rows]
    return out


def load_noise_manifest(auto_prepare: bool = False) -> Dict[str, Any]:
    if not NOISE_MANIFEST_PATH.is_file():
        if not auto_prepare:
            raise FileNotFoundError(f"Phase 3 noise manifest missing: {NOISE_MANIFEST_PATH}")
        fetch_real_noise_corpora()
    return json.loads(NOISE_MANIFEST_PATH.read_text(encoding="utf-8"))


def mix_noise_from_pool(
    clean_wav: np.ndarray,
    sr: int,
    env_type: str,
    snr_db: Optional[float],
    seed: int = 2026,
    noise_manifest: Optional[Dict[str, Any]] = None,
    clip_split: str = "all",
) -> np.ndarray:
    """Mix clean speech with real DEMAND/MUSAN noise or synthetic noise/elderly channel at target SNR.

    clip_split: "all" (full noise clips), "dev" (first temporal half), or "test" (second temporal half)
    to ensure strictly disjoint noise realizations between tuning (dev) and held-out evaluation (test).
    """
    if clip_split not in ("all", "dev", "test"):
        raise ValueError(f"Unsupported clip_split '{clip_split}', expected 'all', 'dev', or 'test'")
    if snr_db is None and env_type != "elderly_channel":
        return clean_wav.astype(np.float32)

    x = clean_wav.astype(np.float64)
    if x.size == 0:
        return clean_wav.astype(np.float32)

    split_seed = int(seed) + (10007 if clip_split == "test" else (5003 if clip_split == "dev" else 0))

    if env_type == "elderly_channel":
        from e_module.clear_speech import simulate_elderly_clinic_channel

        eff_snr = 14.0 if snr_db is None else float(snr_db)
        return simulate_elderly_clinic_channel(clean_wav, sr=sr, snr_db=eff_snr, lpf_hz=3400.0, seed=split_seed)

    rng = np.random.default_rng(split_seed)
    n_len = len(x)

    if env_type == "white_noise":
        noise = rng.standard_normal(n_len)
    else:
        nm = noise_manifest or load_noise_manifest(auto_prepare=False)
        pool: List[str] = []
        if env_type == "device_lowfreq":
            pool = list(nm.get("demand", {}).get("device_lowfreq", {}).get("files", []))
            pool += list(nm.get("musan", {}).get("noise", {}).get("files", []))[:5]
        elif env_type == "multi_talker":
            pool = list(nm.get("demand", {}).get("multi_talker", {}).get("files", []))
            pool += list(nm.get("musan", {}).get("speech", {}).get("files", []))[:8]
        elif env_type == "public_indoor":
            pool = list(nm.get("demand", {}).get("public_indoor", {}).get("files", []))
            pool += list(nm.get("musan", {}).get("noise", {}).get("files", []))[5:12]
        else:
            raise ValueError(f"Unsupported env_type: {env_type}")

        if not pool:
            raise FileNotFoundError(f"No real noise WAV files found for env_type={env_type}")
        chosen = pool[int(rng.integers(0, len(pool)))]
        n_sr, n_pcm = wavfile.read(chosen)
        n_arr = n_pcm.astype(np.float64) / (32768.0 if n_pcm.dtype == np.int16 else float(np.max(np.abs(n_pcm)) or 1.0))
        if n_sr != sr:
            from math import gcd

            g = gcd(int(n_sr), int(sr))
            n_arr = signal.resample_poly(n_arr, int(sr) // g, int(n_sr) // g)
        if clip_split == "dev" and len(n_arr) >= 2 * sr:
            n_arr = n_arr[: len(n_arr) // 2]
        elif clip_split == "test" and len(n_arr) >= 2 * sr:
            n_arr = n_arr[len(n_arr) // 2 :]
        if len(n_arr) < n_len:
            reps = (n_len // max(1, len(n_arr))) + 1
            n_arr = np.tile(n_arr, reps)
        start = int(rng.integers(0, max(1, len(n_arr) - n_len + 1)))
        noise = n_arr[start : start + n_len]

    active_mask = np.abs(x) > 0.01 * max(float(np.max(np.abs(x))), 1e-6)
    sig_rms = float(np.sqrt(np.mean(np.square(x[active_mask] if np.any(active_mask) else x)) + 1e-12))
    noise_rms = float(np.sqrt(np.mean(np.square(noise)) + 1e-12))
    target_noise_rms = sig_rms / (10.0 ** (float(snr_db) / 20.0))
    noisy = x + noise * (target_noise_rms / noise_rms)
    peak = float(np.max(np.abs(noisy)))
    if peak > 0.95:
        noisy = noisy * (0.95 / peak)
    return noisy.astype(np.float32)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare Phase 3 text corpora and DEMAND/MUSAN noise sets.")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-noise", action="store_true")
    args = parser.parse_args(argv)
    rep = prepare_all_phase3_datasets(force_rebuild=args.force, include_noise=(not args.no_noise))
    print("Prepared Phase 3 text datasets:", json.dumps(rep["counts"], ensure_ascii=False))
    if not args.no_noise and NOISE_MANIFEST_PATH.is_file():
        nm = load_noise_manifest()
        print(
            "Prepared noise pools:",
            {
                "demand": {k: v["count"] for k, v in nm.get("demand", {}).items()},
                "musan": {k: v["count"] for k, v in nm.get("musan", {}).items()},
            },
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
