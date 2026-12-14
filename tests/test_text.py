import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gpac_apply import MANUAL_TSV, is_clean_amharic_sentence, load_manual_sentences, sentence_key
from gui.tagger import LoadedPOSTagger
from text_norm import merge_phrases, raw_sentences, tokenize_raw_sentence
from train_hmm import select_phrases
from viterbi import load_tsv_sentences


ROOT = Path(__file__).resolve().parents[1]


class TokenizerTests(unittest.TestCase):
    def test_numeric_punctuation(self):
        self.assertEqual(tokenize_raw_sentence("በ1967አ.ም"), ["በ1967አ.ም"])
        self.assertEqual(tokenize_raw_sentence("12.5,ብር 12.5."), ["12.5", ",", "ብር", "12.5", "."])
        self.assertEqual(tokenize_raw_sentence("በ1993/94 ከ350።"), ["በ1993/94", "ከ350", "።"])

    def test_abbreviations_and_spelling(self):
        self.assertEqual(tokenize_raw_sentence("ዶ/ር አበበ ዓ.ም. ፡፡"), ["ዶ/ር", "አበበ", "አ.ም.", "።"])

    def test_dotted_forms_do_not_restart_viterbi(self):
        tagger = LoadedPOSTagger(ROOT / "models")
        for form in ("ኢ.ኤ.አ", "እ . አ . አ", "ኤፍ.ንኮዶ", "ደ. አበበ"):
            with self.subTest(form=form):
                tokens = tagger.tag_text(f"ዛሬ {form} መጣ።")["tokens"]
                self.assertEqual(sum(t["backpointer"] == "START" for t in tokens), 1)

    def test_ethiopic_punctuation(self):
        self.assertEqual(tokenize_raw_sentence("12.5፥ብር አለ፦"), ["12.5", "፥", "ብር", "አለ", "፦"])
        self.assertEqual(list(raw_sentences("ልጁ መጣ፧ እናቱ ሄደች፨")),
                         [["ልጁ", "መጣ", "፧"], ["እናቱ", "ሄደች", "፨"]])

    def test_terminal_clusters_and_closing_quotes(self):
        self.assertEqual(list(raw_sentences('“ልጁ መጣ!?” እናቱ ሄደች።')),
                         [["“", "ልጁ", "መጣ", "!", "?", "”"], ["እናቱ", "ሄደች", "።"]])
        self.assertEqual(list(raw_sentences('መጣ። "ሄደ።"')), [["መጣ", "።"], ['"', "ሄደ", "።", '"']])
        first, second = raw_sentences("(ልጁ ዛሬ ወደ ቤት መጣ።) እናቱ ሄደች።")
        self.assertEqual(first[-2:], ["።", ")"])
        self.assertTrue(is_clean_amharic_sentence(first))
        self.assertEqual(second[0], "እናቱ")

    def test_extra_split_is_an_error_even_if_tokens_match(self):
        words = ["ልጁ", "መጣ", "!", "እናቱ", "ሄደች", "።"]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "boundaries.csv"
            select_phrases([], [(1, words, [])], set(words), path)
            with path.open() as fh:
                row = next(csv.DictReader(fh))
        self.assertEqual(float(row["f1"]), 1.0)
        self.assertEqual(row["segmentation_errors"], "1")
        self.assertEqual(row["exact_sentences"], "0")

    def test_longest_phrase_wins(self):
        words = ["ኤች", "አይ", "ቪ", "ኤድስ", "።"]
        phrases = {"ኤች አይ ቪ", "ኤች አይ ቪ ኤድስ"}
        self.assertEqual(merge_phrases(words, phrases), ["ኤች አይ ቪ ኤድስ", "።"])

    def test_sentences_decode_independently(self):
        tagger = LoadedPOSTagger(ROOT / "models")
        phrase = tagger.tag_text("በአዲስ አበባ።")["tokens"][0]
        self.assertEqual(phrase["word"], "በአዲስ አበባ")
        first, second = "ልጁ መጣ።", "የመንዲ-አሶሳ የዲዛይን ክለሳ ስራ ተጠናቋል።"
        a, b = tagger.tag_sentence(first), tagger.tag_sentence(second)
        both = tagger.tag_text(first + " " + second)
        self.assertEqual(both["tokens"], a["tokens"] + b["tokens"])
        self.assertAlmostEqual(both["log_prob"], a["log_prob"] + b["log_prob"])
        self.assertEqual(tagger.tag_text("  ")["tokens"], [])

    def test_gpac_gold_is_excluded_across_different_boundaries(self):
        self.assertEqual(sentence_key(["አለው", "?", "?"]), sentence_key(["አለው", "?"]))
        self.assertEqual(sentence_key(["15", "/", "2009"]), sentence_key(["15/2009"]))
        manual = load_manual_sentences(MANUAL_TSV, LoadedPOSTagger(ROOT / "models").tags)
        gold = {sentence_key(row[0] for row in rows) for rows in manual.values()}
        tagged = load_tsv_sentences(ROOT / "outputs/gpac/gpac_500_tagged.tsv")
        automatic = {sentence_key(words) for _, words, _ in tagged}
        self.assertEqual(len(automatic), 500)
        self.assertTrue(automatic.isdisjoint(gold))
