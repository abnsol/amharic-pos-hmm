import unittest
from pathlib import Path

from gui.tagger import LoadedPOSTagger

from text_norm import tokenize_raw_sentence


class TokenizerTests(unittest.TestCase):
    def test_numeric_punctuation(self):
        self.assertEqual(tokenize_raw_sentence("12.5,ብር 12.5."), ["12.5", ",", "ብር", "12.5", "."])
        self.assertEqual(tokenize_raw_sentence("በ1993/94 ከ350።"), ["በ1993/94", "ከ350", "።"])

    def test_abbreviations_and_spelling(self):
        self.assertEqual(tokenize_raw_sentence("ዶ/ር አበበ ዓ.ም. ፡፡"), ["ዶ/ር", "አበበ", "አ.ም.", "።"])

    def test_sentences_decode_independently(self):
        tagger = LoadedPOSTagger(Path(__file__).resolve().parents[1] / "models")
        first, second = "ልጁ መጣ።", "የመንዲ-አሶሳ የዲዛይን ክለሳ ስራ ተጠናቋል።"
        a, b = tagger.tag_sentence(first), tagger.tag_sentence(second)
        both = tagger.tag_text(first + " " + second)
        self.assertEqual(both["tokens"], a["tokens"] + b["tokens"])
        self.assertAlmostEqual(both["log_prob"], a["log_prob"] + b["log_prob"])
        self.assertEqual(tagger.tag_text("  ")["tokens"], [])
