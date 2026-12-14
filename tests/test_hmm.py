import unittest
from itertools import product

import numpy as np

from train_hmm import build_vocab, count_training_events, smooth_parameters
from viterbi import viterbi_decode


class HMMTests(unittest.TestCase):
    def test_counts_stop_at_boundaries_and_pool_singletons(self):
        sentences = [
            (1, ["ልጁ", "መጣ"], ["N", "V"]),
            (2, ["ልጁ", "ሄደ"], ["N", "V"]),
            (3, ["መጣ", "ልጁ"], ["V", "N"]),
        ]
        _, ids, known = build_vocab(sentences, 1, "single")
        counts = count_training_events(sentences, ["N", "V"], ids, known, "single")
        starts, transitions, emissions = counts
        np.testing.assert_array_equal(starts, [2, 1])
        np.testing.assert_array_equal(transitions, [[0, 2], [1, 0]])
        np.testing.assert_array_equal(emissions[:, ids["<UNK>"]], [0, 1])
        pi, A, B = smooth_parameters(*counts, alpha=1)
        np.testing.assert_allclose(pi, [3/5, 2/5])
        np.testing.assert_allclose(A, [[1/4, 3/4], [2/3, 1/3]])
        np.testing.assert_allclose(B[:, ids["<UNK>"]], [1/6, 2/6])
        np.testing.assert_allclose(B.sum(axis=1), 1)

    def test_viterbi_matches_exhaustive_search(self):
        pi = np.array([0.7, 0.3])
        A = np.array([[0.4, 0.6], [0.9, 0.1]])
        B = np.array([[0.6, 0.3, 0.1], [0.1, 0.6, 0.3]])
        ids = {"ልጁ": 0, "መጣ": 1, "<UNK>": 2}
        words = ["ልጁ", "ሄደ", "መጣ"]

        def probability(path):
            p = pi[path[0]] * B[path[0], 0]
            for prev, tag, word in zip(path, path[1:], [2, 1]):
                p *= A[prev, tag] * B[tag, word]
            return p

        best = max(product(range(2), repeat=3), key=probability)
        tags, score, _ = viterbi_decode(words, ["N", "V"], np.log(pi), np.log(A), np.log(B), ids)
        self.assertEqual(tags, ["NV"[i] for i in best])
        self.assertAlmostEqual(score, np.log(probability(best)))
