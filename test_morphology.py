"""Check Russian suffix conflation without losing identifiers or query terms."""

import unittest

import numpy as np

from morphology import MorphologyRanker, StemAnalyzer
from solution import BM25FRanker, FieldIndex
from text_processing import WordAnalyzer


class MorphologyTests(unittest.TestCase):
    def test_inflections_collapse_but_identifiers_are_preserved(self):
        analyzer = StemAnalyzer()
        words = analyzer('\u043c\u0430\u0448\u0438\u043d\u044b \u043c\u0430\u0448\u0438\u043d\u0443 X2 abc123 7 a')
        self.assertEqual(words[0], words[1])
        self.assertEqual(words[2:], ['x2', 'abc123', '7', 'a'])

    def test_query_inflections_do_not_double_count_the_same_stem(self):
        documents = [('car', '\u043c\u0430\u0448\u0438\u043d\u0430', ''), ('other', 'other', '')]
        ranker = BM25FRanker(FieldIndex(iter(documents), analyzer=StemAnalyzer()))
        ids = ['car', 'other']
        np.testing.assert_array_equal(
            ranker.score('\u043c\u0430\u0448\u0438\u043d\u044b', ids),
            ranker.score('\u043c\u0430\u0448\u0438\u043d\u044b \u043c\u0430\u0448\u0438\u043d\u0443', ids),
        )

    def test_oov_exact_channel_does_not_hide_stem_match(self):
        documents = [('car', '\u043c\u0430\u0448\u0438\u043d\u0430', ''), ('other', 'other', '')]
        exact = BM25FRanker(FieldIndex(iter(documents), analyzer=WordAnalyzer('normalized')))
        stem = BM25FRanker(FieldIndex(iter(documents), analyzer=StemAnalyzer()))
        query = '\u043c\u0430\u0448\u0438\u043d\u044b'
        np.testing.assert_array_equal(exact.score(query, ['car', 'other']), [0, 0])
        scores = MorphologyRanker(exact, stem, 0.5).score(query, ['car', 'other'])
        self.assertGreater(scores[0], scores[1])
        self.assertTrue(np.isfinite(scores).all())


if __name__ == '__main__':
    unittest.main()
