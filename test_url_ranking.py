"""Check decoded URL evidence and independently calculated weighted scores."""

import math
import unittest

import numpy as np

from solution import BM25Ranker, TextIndex
from url_ranking import URLIndex, URLRanker, url_text


class URLRankingTests(unittest.TestCase):
    def test_decoding_and_component_views(self):
        documents = [
            ('a', 'https://hostword.example/%D0%BA%D0%BE%D1%82/alpha%20beta?needle=yes#fragment'),
            ('b', 'other.example:8080/second?hidden=value'),
        ]
        full = URLIndex(iter(documents), 'full')
        path = URLIndex(iter(documents), 'path')
        full_ranker = BM25Ranker(full)
        path_ranker = BM25Ranker(path)
        for term in ('hostword', 'needle', '\u043a\u043e\u0442', 'alpha', 'beta'):
            self.assertGreater(full_ranker.score(term, ['a'])[0], 0)
        for term in ('hostword', 'needle', 'fragment'):
            np.testing.assert_array_equal(path_ranker.score(term, ['a', 'b']), [0, 0])
        self.assertGreater(path_ranker.score('\u043a\u043e\u0442', ['a'])[0], 0)
        self.assertGreater(full_ranker.score('other', ['b'])[0], 0)
        self.assertEqual(url_text('example.org/alpha%3Fbeta?query=value', 'path'), '/alpha?beta')
        self.assertIn('%ZZ', url_text('example.org/%ZZ%FF'))

    def test_weighted_score_matches_independent_formula(self):
        ids = ['a', 'b']
        base = BM25Ranker(TextIndex(iter([('a', 'alpha'), ('b', 'beta')])), 0.9, 0.5)
        urls = URLIndex(iter([('a', 'example.org/beta'), ('b', 'example.org/alpha/alpha')]), 'path')
        ranker = URLRanker(base, urls, 0.3)
        idf = math.log(1 + 1.5 / 1.5)
        # Base documents have equal length and a single alpha occurrence in a.
        # URL lengths are 1 and 2, mean 1.5, with two alpha occurrences in b.
        url_b = idf * 2 * 1.9 / (2 + 0.9 * (0.5 + 0.5 * 2 / 1.5))
        np.testing.assert_allclose(ranker.score('alpha', ids), [idf, 0.3 * url_b], rtol=1e-14)
        np.testing.assert_array_equal(URLRanker(base, urls, 0).score('alpha', ids), base.score('alpha', ids))
        self.assertGreater(URLRanker(base, urls, 3).score('alpha', ids)[1], idf)



if __name__ == '__main__':
    unittest.main()
