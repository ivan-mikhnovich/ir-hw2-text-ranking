"""Check positional features and real weighted BM25F consumers independently."""

import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from proximity_ranking import ProximityRanker, build_features, shortest_window
from solution import BM25FRanker, FieldIndex, iter_field_docs
from tune_proximity import CachedEvaluation, bootstrap_delta, coordinate_descent


class ProximityRankingTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.corpus = Path(self.directory.name) / 'docs.tsv'

    def prepare(self, documents, queries):
        self.corpus.write_text(''.join(f'{doc}\tunused\t{title}\t{body}\n'
                                       for doc, title, body in documents), encoding='utf-8')
        index = FieldIndex(iter_field_docs(self.corpus))
        return index, build_features(self.corpus, queries, index)

    def test_shortest_windows_match_independent_exhaustive_search(self):
        cases = (
            ([], {'alpha'}),
            (['alpha', 'beta'], set()),
            (['alpha', 'noise', 'beta', 'alpha', 'beta'], {'alpha', 'beta'}),
            (['alpha', 'noise', 'beta', 'noise', 'gamma'], {'alpha', 'beta', 'gamma'}),
            (['alpha', 'alpha', 'beta', 'beta', 'gamma', 'alpha'], {'alpha', 'gamma'}),
            (['alpha', 'beta', 'alpha'], {'alpha', 'missing'}),
            (['noise', 'alpha', 'noise'], {'alpha'}),
        )
        for tokens, required in cases:
            with self.subTest(tokens=tokens, required=required):
                windows = [end - start for start in range(len(tokens))
                           for end in range(start + 1, len(tokens) + 1)
                           if required and required <= set(tokens[start:end])]
                self.assertEqual(shortest_window(tokens, required), min(windows, default=0))

    def test_coverage_window_and_phrase_have_different_fields(self):
        documents = [('a', 'alpha beta', 'alpha filler beta'),
                     ('b', 'alpha', 'beta alpha')]
        _, features = self.prepare(documents, {'a': {'alpha beta'}, 'b': {'alpha beta'}})
        # Both query terms occur in both of the two documents: IDF = log(1.2).
        scale = 2 * math.log(1.2)
        np.testing.assert_allclose(features['alpha beta', 'a'], scale * np.array([1, 2 / 3, 1]))
        np.testing.assert_allclose(features['alpha beta', 'b'], scale * np.array([0.5, 1, 0]))

    def test_missing_known_and_oov_terms_remain_requirements(self):
        documents = [('a', 'alpha', 'alpha alpha'), ('b', 'beta', 'filler')]
        _, features = self.prepare(documents, {'a': {'alpha beta', 'alpha unseen'}})
        known_scale = 2 * math.log(2)
        np.testing.assert_allclose(features['alpha beta', 'a'], [known_scale / 2, 0, 0])
        np.testing.assert_allclose(features['alpha unseen', 'a'], [math.log(2) / 2, 0, 0])

    def test_repeated_query_terms_do_not_change_coverage_but_do_change_phrase(self):
        documents = [('a', 'alpha beta alpha', 'alpha beta alpha'),
                     ('b', 'alpha beta', 'alpha beta')]
        queries = {'a': {'alpha beta alpha'}, 'b': {'alpha beta alpha'}}
        _, features = self.prepare(documents, queries)
        scale = 2 * math.log(1.2)
        np.testing.assert_allclose(features['alpha beta alpha', 'a'], scale * np.array([1, 1, 1.25]))
        np.testing.assert_allclose(features['alpha beta alpha', 'b'], scale * np.array([1, 1, 0]))

    def test_phrase_match_handles_overlapping_repeated_prefixes(self):
        query = 'alpha beta alpha beta gamma'
        documents = [('a', 'alpha beta alpha beta alpha beta gamma',
                      'alpha beta alpha beta gamma')]
        _, features = self.prepare(documents, {'a': {query}})
        scale = 3 * math.log(4 / 3)
        np.testing.assert_allclose(features[query, 'a'], scale * np.array([1, 1, 1.25]))

    def test_tokenizer_is_raw_lowercase_two_word_characters(self):
        query = 'A ALPHA, beta!'
        documents = [('a', 'a Alpha-beta', 'BETA / alpha'), ('b', 'other', 'word')]
        _, features = self.prepare(documents, {'a': {query}})
        np.testing.assert_allclose(features[query, 'a'], 2 * math.log(2) * np.array([1, 1, 1]))

    def test_phrase_never_crosses_title_body_boundary(self):
        _, features = self.prepare([('a', 'alpha', 'beta')], {'a': {'alpha beta'}})
        scale = 2 * math.log(4 / 3)
        np.testing.assert_allclose(features['alpha beta', 'a'], [scale / 2, 0, 0])

    def test_empty_and_fully_unknown_queries_have_zero_features(self):
        queries = {'a': {'', 'a ! x', 'unseen'}}
        _, features = self.prepare([('a', 'alpha', 'beta')], queries)
        for query in queries['a']:
            np.testing.assert_array_equal(features[query, 'a'], np.zeros(3))

    def test_only_requested_pairs_are_retained(self):
        documents = [('a', 'alpha', 'beta'), ('b', 'alpha beta', 'other'), ('c', 'other', 'word')]
        _, features = self.prepare(documents, {'a': {'alpha'}, 'b': {'beta'}})
        self.assertEqual(set(features), {('alpha', 'a'), ('beta', 'b')})

    def test_real_weighted_consumer_matches_independent_bm25f_formula(self):
        documents = [('a', 'alpha', 'beta'), ('b', 'beta', 'alpha')]
        index, features = self.prepare(documents, {'a': {'alpha'}, 'b': {'alpha'}})
        base = BM25FRanker(index, 0.9, 0.5, 0.75, 2)
        ranker = ProximityRanker(base, features, (0.3, 0.1, 0.2))
        idf = math.log(1.2)
        # All field lengths equal their own mean: title TF=2 after weighting,
        # body TF=1, and saturation is applied to those combined frequencies.
        expected = [idf * (2 * 1.9 / 2.9 + 0.3 + 0.2),
                    idf * (1.9 / 1.9 + 0.1 + 0.25 * 0.2)]
        np.testing.assert_allclose(ranker.score('alpha', ['a', 'b']), expected, rtol=1e-14)
        np.testing.assert_allclose(ranker.score('alpha', ['b', 'a']), expected[::-1], rtol=1e-14)
        np.testing.assert_array_equal(ProximityRanker(base, {}, (0, 0, 0)).score('alpha', ['a', 'b']),
                                      base.score('alpha', ['a', 'b']))

    def test_real_consumer_empty_query_and_empty_candidates(self):
        index, features = self.prepare([('a', 'alpha', 'beta')], {'a': {''}})
        ranker = ProximityRanker(BM25FRanker(index), features, (1, 1, 1))
        np.testing.assert_array_equal(ranker.score('', ['a']), [0])
        np.testing.assert_array_equal(ranker.score('', []), [])

    def test_coordinate_selection_preserves_zero_ties_and_first_improvement_tie(self):
        evaluation = CachedEvaluation(
            [np.array([0.2, 0.0])], [np.array([[0, 0, 0], [1, 0, 0]])],
            [[0, 1]], [['a', 'b']],
        )
        self.assertEqual(coordinate_descent(evaluation, [0]), (0.3, 0.0, 0.0))
        tied = CachedEvaluation([np.zeros(2)], [np.zeros((2, 3))], [[0, 1]], [['a', 'b']])
        self.assertEqual(coordinate_descent(tied, [0]), (0.0, 0.0, 0.0))

    def test_bootstrap_is_deterministic_and_preserves_constant_delta(self):
        expected = {'mean': 0.25, 'ci95': [0.25, 0.25]}
        self.assertEqual(bootstrap_delta([0.25] * 7), expected)
        self.assertEqual(bootstrap_delta([-0.1, 0, 0.2]), bootstrap_delta([-0.1, 0, 0.2]))


if __name__ == '__main__':
    unittest.main()
