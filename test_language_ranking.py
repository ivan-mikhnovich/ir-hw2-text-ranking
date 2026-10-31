"""Compare query-likelihood scores with independent scalar probabilities."""

import math
import unittest

import numpy as np

from language_ranking import LanguageRanker
from solution import TextIndex


class LanguageTests(unittest.TestCase):
    def test_smoothing_matches_probability_definition_with_empty_document(self):
        index = TextIndex(iter([('a', 'alpha alpha beta'), ('b', 'beta gamma'), ('c', '')]))
        counts = [(2, 1), (0, 1), (0, 0)]
        lengths = [3, 2, 0]
        for model, parameter in (('dirichlet', 500), ('jm', 0.3)):
            ranker = LanguageRanker(index, model, parameter)
            expected = []
            for row, length in zip(counts, lengths):
                score = 0
                for frequency in row:
                    if model == 'dirichlet':
                        probability = (frequency + parameter * 0.4) / (length + parameter)
                        constant = 0.4
                    else:
                        probability = (1 - parameter) * (frequency / length if length else 0) + parameter * 0.4
                        constant = parameter * 0.4
                    score += math.log(probability) - math.log(constant)
                expected.append(score)
            with self.subTest(model=model), np.errstate(all='raise'):
                np.testing.assert_allclose(ranker.score('alpha beta', ['a', 'b', 'c']), expected, atol=1e-14)
                np.testing.assert_array_equal(ranker.score('unknown', ['a', 'c']), [0, 0])
                np.testing.assert_array_equal(ranker.score('alpha alpha', ['a', 'b']), ranker.score('alpha', ['a', 'b']))


if __name__ == '__main__':
    unittest.main()
