import unittest
from importlib.util import find_spec

from c_module.faq import FaqIndex, make_token_counter


ENTRIES = [
    {"faq_id": "arrival", "question": "窗口签到", "variants": ["自助签到"], "answer": "先签到。"},
    {"faq_id": "payment", "question": "窗口缴费", "variants": [], "answer": "先缴费。"},
]


class FaqMatchingTests(unittest.TestCase):
    def test_character_features_have_unigrams_and_bigrams(self):
        counts = make_token_counter("char")("ＡＢ，签到")
        self.assertEqual(counts, {"a": 1, "b": 1, "ab": 1, "签": 1, "到": 1, "签到": 1})

    def test_edit_ranks_variants_and_rejects_unrelated_input(self):
        index = FaqIndex(ENTRIES, retriever="edit")
        ranking = index.rank("自助签倒！")
        self.assertEqual(ranking[0], ("arrival", 0.75))
        self.assertEqual(len(ranking), len(ENTRIES))
        self.assertEqual(index.search("。")[0]["status"], "no_match")
        self.assertEqual(index.search("天气")[0]["status"], "no_match")

    def test_pkuseg_requires_local_model(self):
        with self.assertRaisesRegex(ValueError, "--pkuseg-model"):
            FaqIndex(ENTRIES, segmenter="pkuseg")

    @unittest.skipUnless(find_spec("pypinyin"), "pypinyin is optional")
    def test_pinyin_adds_evidence_for_raw_homophone_and_preserves_rejection(self):
        lexical = FaqIndex(ENTRIES, segmenter="char")
        assisted = FaqIndex(ENTRIES, segmenter="char", pinyin_assist=True)
        self.assertEqual(lexical.search("窗口迁稻")[0]["status"], "no_match")
        self.assertEqual(assisted.search("窗口迁稻")[0]["faq_id"], "arrival")
        self.assertEqual(assisted.search("天气")[0]["status"], "no_match")


if __name__ == "__main__":
    unittest.main()
