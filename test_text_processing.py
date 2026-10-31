"""Check that word analysis preserves useful query distinctions."""

import unittest

from solution import BM25FRanker, FieldIndex
from text_processing import WordAnalyzer


class WordAnalysisTests(unittest.TestCase):
    def test_single_digit_changes_episode_ranking(self):
        documents = [('first', 'series 1 episode', ''), ('second', 'series 2 episode', '')]
        index = FieldIndex(iter(documents), analyzer=WordAnalyzer('all'))
        ranker = BM25FRanker(index)
        ids = ['first', 'second']
        first = ranker.score('series 1', ids)
        second = ranker.score('series 2', ids)
        self.assertGreater(first[0], first[1])
        self.assertGreater(second[1], second[0])

    def test_normalization_keeps_i_short_and_folds_yo(self):
        analyzer = WordAnalyzer('normalized')
        self.assertEqual(
            analyzer('\u0419 \u0415\u0308 \u0415\u0301 1 a'),
            ['\u0439', '\u0435', '\u0435', '1', 'a'],
        )

    def test_empty_or_punctuation_query_has_no_matches(self):
        index = FieldIndex(iter([('doc', 'a 1', '')]), analyzer=WordAnalyzer('all'))
        ranker = BM25FRanker(index, b_title=1, b_body=1)
        self.assertEqual(ranker.score('!?', ['doc']).tolist(), [0.0])


if __name__ == '__main__':
    unittest.main()
