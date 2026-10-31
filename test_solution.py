"""Check BM25 saturation, document lengths, and empty matches."""

import math
import unittest

import numpy as np

from solution import BM25Ranker, TextIndex, TfidfRanker


class BM25Tests(unittest.TestCase):
    def setUp(self):
        self.documents = [
            ('a', 'alpha alpha beta'), ('b', 'beta gamma gamma gamma'),
            ('c', ''), ('d', 'alpha delta'),
        ]
        self.index = TextIndex(iter(self.documents))

    def test_scores_match_scalar_formula_at_length_boundaries(self):
        frequencies = [{'alpha': 2, 'beta': 1}, {'beta': 1}, {}, {'alpha': 1}]
        lengths = [3, 4, 0, 2]
        idf = math.log(1 + (4 - 2 + 0.5) / (2 + 0.5))
        for k1 in (0.3, 1.2, 5.0):
            for b in (0, 0.75, 1):
                with self.subTest(k1=k1, b=b), np.errstate(all='raise'):
                    ranker = BM25Ranker(self.index, k1, b)
                    expected = []
                    for counts, length in zip(frequencies, lengths):
                        score = 0
                        for term in ('alpha', 'beta'):
                            tf = counts.get(term, 0)
                            if tf:
                                score += idf * tf * (k1 + 1) / (
                                    tf + k1 * (1 - b + b * length / 2.25)
                                )
                        expected.append(score)
                    np.testing.assert_allclose(
                        ranker.score('alpha beta', ['a', 'b', 'c', 'd']),
                        expected, rtol=1e-14,
                    )

    def test_query_repetition_and_missing_terms(self):
        ranker = BM25Ranker(self.index, b=1)
        ids = ['c', 'd', 'b', 'a']
        with np.errstate(all='raise'):
            expected = ranker.score('alpha', ids)
            np.testing.assert_array_equal(
                ranker.score('alpha alpha unknown', ids), expected,
            )
            for query in ('', 'unknown', 'a x 7'):
                np.testing.assert_array_equal(
                    ranker.score(query, ids), np.zeros(4),
                )

    def test_tfidf_does_not_change_bm25_corpus_counts(self):
        ranker = BM25Ranker(self.index)
        before = ranker.score('alpha beta', ['a', 'b', 'd'])
        TfidfRanker(self.index)
        np.testing.assert_array_equal(
            ranker.score('alpha beta', ['a', 'b', 'd']), before,
        )


if __name__ == '__main__':
    unittest.main()
