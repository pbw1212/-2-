"""离线 FAQ 检索，支持词项、字符编辑距离和可选的拼音融合。"""

import logging
import math
import os
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from pathlib import Path

DOMAIN_TERMS = tuple(dict.fromkeys((
    "检查报告", "身份证", "医保卡", "电子医保码", "医保电子凭证", "就诊卡", "处方单",
    "门诊楼", "报到窗口", "缴费窗口", "自助机", "预约号", "挂号费", "怎么走",
    "复诊", "证件", "病历本", "病历", "报告", "检查", "资料", "材料",
    "携带", "带上", "忘带", "丢了", "排队", "候诊",
    "预约", "挂号", "登记", "报到", "签到", "取号", "加号",
    "改期", "改时间", "取消", "迟到", "提前", "到院", "分钟",
    "地点", "窗口", "楼层", "哪里", "哪儿",
    "家属", "陪同", "代办", "代约", "缴费", "费用", "支付", "结算",
    "智能手机", "老人机", "手机", "电话", "通知", "打印", "补打", "凭证", "凭条",
    "空腹", "吃饭", "抽血", "中药代煎", "代煎", "中药房", "西药房",
    "降压药", "慢性病", "高血压", "糖尿病", "冠心病", "药盒", "用药清单",
    "轮椅", "导医台", "志愿者", "优先窗口", "跨科室", "换医生", "换科室",
    "康复科", "骨科", "心内科", "神经内科", "中医科", "眼科", "口腔科", "皮肤科",
)))
TOKEN = re.compile(
    "|".join(map(re.escape, sorted(DOMAIN_TERMS, key=len, reverse=True)))
    + r"|[a-z0-9]+|[\u3400-\u9fff]"
)
BUILTIN_STOP_WORDS = frozenset("我 你 您 的 了 吗 呢 吧 要 该 想 请 能 可以".split())
STOP_WORDS = frozenset(
    "我 你 您 的 了 吗 呢 吧 呀 啊 啦 要 该 想 请 能 可 可以 行 需要 是不是 还是 或者 一下 这个 那个 在 有 去 到 和 与 及 一个 怎么 样 如何 什么 哪些 哪个 哪儿 哪里 多少 多久 几"
    .split()
)
DEFAULT_THRESHOLDS = {
    "builtin": {"tfidf": (0.30, 0.06), "bm25": (6.5, 0.50)},
    "jieba": {"tfidf": (0.25, 0.06), "bm25": (6.0, 1.0)},
    # 新方法暂用起始阈值，正式对照用开发集校准。
    "char": {"tfidf": (0.30, 0.06), "bm25": (8.0, 1.0)},
    "pkuseg": {"tfidf": (0.30, 0.06), "bm25": (6.0, 1.0)},
}
SEGMENTERS = tuple(DEFAULT_THRESHOLDS)
STAGE2_SEGMENTERS = ("jieba", "char", "pkuseg")
LEXICAL_RETRIEVERS = ("tfidf", "bm25")
RETRIEVERS = (*LEXICAL_RETRIEVERS, "edit")
EDIT_THRESHOLDS = (0.60, 0.08)
PINYIN_THRESHOLDS = (0.65, 0.010)
BM25_K1 = 1.2
BM25_B = 0.75
BIGRAM_WEIGHT = 0.30
PINYIN_MIN_SIMILARITY = 0.75
RRF_K = 60
RRF_DEPTH = 5
PINYIN_WEIGHT = 0.5
_PUNCT_RE = re.compile(r"[^\u3400-\u9fffa-z0-9]+")


def add_faq_options(parser):
    parser.add_argument("--retriever", choices=RETRIEVERS, default="tfidf")
    parser.add_argument("--segmenter", choices=SEGMENTERS, default="builtin")
    parser.add_argument("--pkuseg-model", type=Path, help="本地 PKUSEG 医药模型目录")
    parser.add_argument("--pinyin-assist", action="store_true", help="启用拼音排序融合")


def token_counts(text):
    """内置领域词表与字词分词（不依赖 jieba）。"""
    normalized = unicodedata.normalize("NFKC", text or "").lower()
    return Counter(word for word in TOKEN.findall(normalized) if word not in BUILTIN_STOP_WORDS)


def _normalize(text):
    return unicodedata.normalize("NFKC", text or "").lower()


def _compact(text):
    return _PUNCT_RE.sub("", _normalize(text))


def _char_counts(text):
    normalized = _normalize(text)
    counts = Counter()
    for span in _PUNCT_RE.split(normalized):
        counts.update(span)
        counts.update(span[i:i + 2] for i in range(len(span) - 1))
    return counts


@lru_cache(maxsize=1)
def _load_pkuseg(model_dir):
    try:
        import spacy_pkuseg
    except ImportError as exc:
        raise ImportError(f"无法加载 PKUSEG，请检查 spacy-pkuseg 的安装及依赖：{exc}") from exc
    return spacy_pkuseg.pkuseg(model_name=str(model_dir), user_dict=None)


def make_token_counter(segmenter, *, pkuseg_model=None):
    if segmenter == "builtin":
        return token_counts
    if segmenter == "char":
        return _char_counts
    if segmenter == "pkuseg":
        if pkuseg_model is None:
            raise ValueError("使用 PKUSEG 时需指定本地医药模型目录 --pkuseg-model")
        model_dir = Path(os.path.abspath(pkuseg_model))
        if not all((model_dir / name).is_file() for name in ("features.pkl", "weights.npz")):
            raise ValueError(f"PKUSEG 模型目录缺少 features.pkl 或 weights.npz：{model_dir}")
        tokenizer = _load_pkuseg(model_dir)

        def pkuseg_counts(text):
            return Counter(
                word for word in tokenizer.cut(_normalize(text))
                if word and not _PUNCT_RE.fullmatch(word) and word not in STOP_WORDS
            )

        return pkuseg_counts

    try:
        import jieba
    except ImportError as exc:
        raise ImportError("使用 Jieba 分词前请运行 python -m pip install -r c_module/requirements.txt") from exc

    jieba.setLogLevel(logging.ERROR)
    tokenizer = jieba.Tokenizer()
    for term in DOMAIN_TERMS:
        tokenizer.add_word(term, freq=10000)

    def jieba_counts(text):
        """结合 jieba 词语与中文字符二元组提取特征向量（词语权重高于字二元组）。"""
        normalized = _normalize(text)
        words = [
            word.strip()
            for word in tokenizer.lcut(normalized, cut_all=False)
            if word.strip() and not _PUNCT_RE.fullmatch(word) and word not in STOP_WORDS
        ]
        weights = Counter()
        for word in words:
            weights[f"w:{word}"] += 1.0

        zh_only = "".join(ch for ch in words if any("\u3400" <= c <= "\u9fff" for c in ch))
        zh_chars = [c for c in zh_only if "\u3400" <= c <= "\u9fff"]
        for idx in range(len(zh_chars) - 1):
            bg = zh_chars[idx] + zh_chars[idx + 1]
            weights[f"b:{bg}"] += BIGRAM_WEIGHT
        return weights

    return jieba_counts


def _edit_similarity(left, right):
    """按较长序列归一化，字符与拼音音节使用相同的编辑距离。"""
    if not left or not right:
        return 0.0
    if left == right:
        return 1.0
    if len(left) < len(right):
        left, right = right, left
    previous = list(range(len(right) + 1))
    for row, source in enumerate(left, 1):
        current = [row]
        for column, target in enumerate(right, 1):
            current.append(min(
                previous[column] + 1,
                current[-1] + 1,
                previous[column - 1] + (source != target),
            ))
        previous = current
    return 1 - previous[-1] / len(left)


def _make_pinyin_encoder():
    try:
        from pypinyin import Style, lazy_pinyin
    except ImportError as exc:
        raise ImportError("使用拼音辅助前请安装 pypinyin") from exc

    def encode(text):
        # 以音节计距离，保留声调和原文中的数字、字母。
        return tuple(lazy_pinyin(
            _compact(text), style=Style.TONE3, neutral_tone_with_five=True, errors=list,
        ))

    return encode


def _rank_variants(documents, score_document):
    scores = {}
    for faq_id, document in documents:
        scores[faq_id] = max(scores.get(faq_id, 0.0), score_document(document))
    return sorted(scores.items(), key=lambda item: (-item[1], item[0]))


def _fuse_ranks(lexical, phonetic, lexical_min_score):
    phonetic = [(faq_id, score) for faq_id, score in phonetic if score >= PINYIN_MIN_SIMILARITY]
    supported = {faq_id for faq_id, _ in phonetic}
    lexical = [
        (faq_id, score) for faq_id, score in lexical
        if score > 0 and (score >= lexical_min_score or faq_id in supported)
    ]
    scores = Counter()
    for ranking, weight in ((lexical, 1.0), (phonetic, PINYIN_WEIGHT)):
        previous_score = None
        for position, (faq_id, score) in enumerate(ranking, 1):
            if score != previous_score:
                rank = position
                previous_score = score
            if rank > RRF_DEPTH:
                break
            scores[faq_id] += weight / (RRF_K + rank)
    max_rrf = (1 + PINYIN_WEIGHT) / (RRF_K + 1)
    return [(faq_id, score / max_rrf) for faq_id, score in sorted(
        scores.items(), key=lambda item: (-item[1], item[0]),
    )]


def retrieval_status(ranked, min_score, min_margin):
    if not ranked or ranked[0][1] <= 0 or ranked[0][1] < min_score:
        return "no_match"
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < min_margin:
        return "ambiguous"
    return "ok"


class FaqIndex:
    def __init__(
        self, entries, min_score=None, min_margin=None, *, retriever="tfidf", segmenter="builtin",
        pkuseg_model=None, pinyin_assist=False, lexical_min_score=None,
    ):
        if retriever not in RETRIEVERS:
            raise ValueError(f"未知检索器 {retriever}")
        if segmenter not in SEGMENTERS:
            raise ValueError(f"未知分词方式 {segmenter}")
        if retriever == "edit" and pinyin_assist:
            raise ValueError("拼音融合需要 TF-IDF 或 BM25 作为文字检索方案")
        self.retriever = retriever
        self.segmenter = "none" if retriever == "edit" else segmenter
        self.pinyin_assist = pinyin_assist
        if retriever == "edit":
            default_score, default_margin = EDIT_THRESHOLDS
        else:
            lexical_score, lexical_margin = DEFAULT_THRESHOLDS[segmenter][retriever]
            self._lexical_min_score = lexical_score if lexical_min_score is None else lexical_min_score
            default_score, default_margin = (
                PINYIN_THRESHOLDS if pinyin_assist else (lexical_score, lexical_margin)
            )
        self.entries = {entry["faq_id"]: entry for entry in entries}
        self.min_score = default_score if min_score is None else min_score
        self.min_margin = default_margin if min_margin is None else min_margin
        questions = [
            (entry["faq_id"], question)
            for entry in self.entries.values()
            for question in [entry["question"], *entry["variants"]]
        ]
        if retriever == "edit":
            self.documents = [(faq_id, _compact(question)) for faq_id, question in questions]
            return

        if pinyin_assist:
            self._pinyin = _make_pinyin_encoder()
            self._pinyin_documents = [(faq_id, self._pinyin(question)) for faq_id, question in questions]
        self._token_counts = make_token_counter(segmenter, pkuseg_model=pkuseg_model)
        documents = [(faq_id, self._token_counts(question)) for faq_id, question in questions]
        frequencies = Counter(
            term for _, counts in documents for term in counts
        )
        document_count = len(documents)
        if retriever == "tfidf":
            self.idf = {
                term: math.log((1 + document_count) / (1 + count)) + 1
                for term, count in frequencies.items()
            }
            self.unseen_idf = math.log(1 + document_count) + 1
            self.documents = [
                (faq_id, self._unit_vector(counts)) for faq_id, counts in documents
            ]
        else:
            self.idf = {
                term: math.log1p((document_count - count + 0.5) / (count + 0.5))
                for term, count in frequencies.items()
            }
            average_length = sum(sum(counts.values()) for _, counts in documents) / (document_count or 1)
            self.documents = [
                (faq_id, self._bm25_weights(counts, average_length or 1.0))
                for faq_id, counts in documents
            ]

    def _unit_vector(self, counts):
        weights = {
            term: count * self.idf.get(term, self.unseen_idf) for term, count in counts.items()
        }
        length = math.sqrt(sum(weight ** 2 for weight in weights.values()))
        if length == 0:
            return {}
        return {term: weight / length for term, weight in weights.items()}

    def _bm25_weights(self, counts, average_length):
        length = sum(counts.values())
        length_factor = BM25_K1 * (1 - BM25_B + BM25_B * length / average_length)
        return {
            term: self.idf[term] * count * (BM25_K1 + 1) / (count + length_factor)
            for term, count in counts.items()
        }

    def rank(self, question):
        if self.retriever == "edit":
            query = _compact(question)
            return _rank_variants(self.documents, lambda document: _edit_similarity(query, document))

        counts = self._token_counts(question)
        if self.retriever == "tfidf":
            query = self._unit_vector(counts)
        else:
            # BM25 对精确词项权重 1.0，中文字符二元组权重 BIGRAM_WEIGHT
            query = {
                term: (BIGRAM_WEIGHT if term.startswith("b:") else 1.0)
                for term in counts
            }
        lexical = _rank_variants(
            self.documents,
            lambda document: sum(weight * document.get(term, 0.0) for term, weight in query.items()),
        )
        if not self.pinyin_assist:
            return lexical
        syllables = self._pinyin(question)
        phonetic = []
        if len(syllables) >= 2:
            phonetic = _rank_variants(
                self._pinyin_documents, lambda document: _edit_similarity(syllables, document),
            )
        return _fuse_ranks(lexical, phonetic, self._lexical_min_score)

    def search(self, question):
        ranked = self.rank(question)
        candidates = [
            {"faq_id": faq_id, "score": round(score, 4)}
            for faq_id, score in ranked[:3]
            if score > 0
        ]
        status = retrieval_status(ranked, self.min_score, self.min_margin)
        if status != "ok":
            return {"status": status}, candidates
        faq_id, score = ranked[0]
        return {
            "status": "ok",
            "faq_id": faq_id,
            "answer_text": self.entries[faq_id]["answer"],
            "retrieval_score": round(score, 4),
        }, candidates
