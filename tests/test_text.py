import unittest

from text_norm import tokenize_raw_sentence


class TokenizerTests(unittest.TestCase):
    def test_numeric_punctuation(self):
        self.assertEqual(tokenize_raw_sentence("12.5,ብር 12.5."), ["12.5", ",", "ብር", "12.5", "."])
        self.assertEqual(tokenize_raw_sentence("በ1993/94 ከ350።"), ["በ1993/94", "ከ350", "።"])

    def test_abbreviations_and_spelling(self):
        self.assertEqual(tokenize_raw_sentence("ዶ/ር አበበ ዓ.ም. ፡፡"), ["ዶ/ር", "አበበ", "አ.ም.", "።"])
