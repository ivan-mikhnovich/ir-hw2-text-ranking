"""Check correction normalization and missing-channel behavior in final ranking."""

import unittest

import numpy as np

from integrated_ranking import FinalRanker, IntegratedRanker
from morphology import StemAnalyzer
from solution import BM25FRanker, FieldIndex
from text_processing import WordAnalyzer


class IntegratedTests(unittest.TestCase):
    def test_corrected_oov_query_has_finite_normalized_upper_bound(self):
        documents = [(str(i), 'planet' if i < 10 else 'other', '') for i in range(12)]
        index = FieldIndex(iter(documents), WordAnalyzer('all'))
        config = dict(analyzer='all', spelling='frequency', penalty=0, weight=1,
                      k1=.9, b_title=.5, b_body=.75, title_weight=2)
        ranker = IntegratedRanker(index, config)
        values, scale = ranker.score_with_scale('plnaet', ['0', '11'])
        self.assertGreater(scale, 0)
        self.assertGreater(values[0], values[1])
        self.assertTrue(np.isfinite(values / scale).all())
        self.assertTrue((values / scale <= 1).all())

    def test_stem_channel_can_rank_when_exact_query_is_unknown(self):
        documents = [('car', '\u043c\u0430\u0448\u0438\u043d\u0430', ''), ('other', 'other', '')]
        exact_index = FieldIndex(iter(documents), WordAnalyzer('all'))
        config = dict(analyzer='all', spelling='none', penalty=0, weight=0,
                      k1=.9, b_title=.5, b_body=.75, title_weight=2)
        exact = IntegratedRanker(exact_index, config)
        stem = BM25FRanker(FieldIndex(iter(documents), StemAnalyzer()))
        ranker = FinalRanker(exact, stem, .5)
        scores = ranker.score('\u043c\u0430\u0448\u0438\u043d\u044b', ['other', 'car'])
        self.assertGreater(scores[1], scores[0])
        np.testing.assert_array_equal(ranker.score('', ['car', 'other']), [0, 0])
        self.assertEqual(ranker.score('other', []).size, 0)


if __name__ == '__main__':
    unittest.main()
