"""Check lexical scoring, field normalization, and empty matches."""

import math
import unittest

import numpy as np

from solution import (
    BM25FRanker, BM25Ranker, FieldIndex, TextIndex, TfidfRanker,
)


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


class BM25FTests(unittest.TestCase):
    def setUp(self):
        self.documents = [
            ('a', 'alpha alpha beta', 'alpha gamma'),
            ('b', 'beta', 'beta gamma gamma gamma'),
            ('c', '', ''),
            ('d', '', 'alpha delta'),
        ]
        self.index = FieldIndex(iter(self.documents))
        self.ids = ['a', 'b', 'c', 'd']

    def test_scores_match_independent_scalar_formula(self):
        titles = [{'alpha': 2, 'beta': 1}, {'beta': 1}, {}, {}]
        bodies = [
            {'alpha': 1, 'gamma': 1}, {'beta': 1, 'gamma': 3},
            {}, {'alpha': 1, 'delta': 1},
        ]
        document_frequencies = {'alpha': 2, 'beta': 2, 'gamma': 2, 'delta': 1}
        for k1 in (0.3, 0.9, 5.0):
            for b_title in (0, 0.5, 1):
                for b_body in (0, 0.75, 1):
                    for title_weight in (0, 1, 4):
                        with self.subTest(
                            k1=k1, b_title=b_title, b_body=b_body,
                            title_weight=title_weight,
                        ), np.errstate(all='raise'):
                            expected = []
                            for title, body in zip(titles, bodies):
                                score = 0
                                for term, df in document_frequencies.items():
                                    frequency = 0
                                    if title.get(term, 0):
                                        frequency += title_weight * title[term] / (
                                            1 - b_title + b_title * sum(title.values()) / 1
                                        )
                                    if body.get(term, 0):
                                        frequency += body[term] / (
                                            1 - b_body + b_body * sum(body.values()) / 2
                                        )
                                    idf = math.log(1 + (4 - df + 0.5) / (df + 0.5))
                                    score += idf * (k1 + 1) * frequency / (k1 + frequency)
                                expected.append(score)
                            ranker = BM25FRanker(
                                self.index, k1, b_title, b_body, title_weight,
                            )
                            np.testing.assert_allclose(
                                ranker.score('ALPHA beta gamma delta alpha', self.ids),
                                expected, rtol=1e-14,
                            )

    def test_merged_document_frequency_is_field_union(self):
        expected_df = {'alpha': 2, 'beta': 2, 'gamma': 2, 'delta': 1}
        for term, df in expected_df.items():
            column = self.index.vectorizer.vocabulary_[term]
            self.assertEqual(self.index.df[column], df)
        np.testing.assert_array_equal(self.index.title_lengths, [3, 1, 0, 0])
        np.testing.assert_array_equal(self.index.body_lengths, [2, 4, 0, 2])
        np.testing.assert_array_equal(self.index.lengths, [5, 5, 0, 2])
        self.assertEqual(self.index.title_average_length, 1)
        self.assertEqual(self.index.body_average_length, 2)
        merged = TextIndex((doc_id, title + ' ' + body) for doc_id, title, body in self.documents)
        np.testing.assert_array_equal(self.index.counts.toarray(), merged.counts.toarray())
        np.testing.assert_array_equal(self.index.df, merged.df)
        for ranker_type in (BM25Ranker, TfidfRanker):
            np.testing.assert_allclose(
                ranker_type(self.index).score('alpha beta gamma', self.ids),
                ranker_type(merged).score('alpha beta gamma', self.ids),
                rtol=1e-14,
            )

    def test_single_nonempty_field_reduces_to_bm25(self):
        texts = [('a', 'alpha alpha beta'), ('b', ''), ('c', 'alpha gamma')]
        merged = TextIndex(iter(texts))
        ids = ['c', 'b', 'a']
        for title_only in (False, True):
            index = FieldIndex(
                (doc_id, text if title_only else '', '' if title_only else text)
                for doc_id, text in texts
            )
            for k1 in (0.3, 0.9, 5):
                for b in (0, 0.5, 1):
                    with self.subTest(title_only=title_only, k1=k1, b=b), np.errstate(all='raise'):
                        ranker = BM25FRanker(index, k1, b, b, 1)
                        np.testing.assert_allclose(
                            ranker.score('alpha beta gamma', ids),
                            BM25Ranker(merged, k1, b).score('alpha beta gamma', ids),
                            rtol=1e-14,
                        )
                        parts = ranker.prepare('alpha', ids)
                        empty_lengths = parts[4] if title_only else parts[3]
                        np.testing.assert_array_equal(empty_lengths, np.zeros(3))

    def test_title_weight_changes_only_documents_with_matching_titles(self):
        index = FieldIndex(iter([
            ('title', 'alpha', ''), ('body', '', 'alpha'),
            ('both', 'alpha', 'alpha'), ('none', 'beta', 'beta'),
        ]))
        ids = ['title', 'body', 'both', 'none']
        equal = BM25FRanker(index, b_title=0, b_body=0, title_weight=1)
        boosted = BM25FRanker(index, b_title=0, b_body=0, title_weight=4)
        without_title = BM25FRanker(index, b_title=0, b_body=0, title_weight=0)
        baseline, actual = equal.score('alpha', ids), boosted.score('alpha', ids)
        self.assertEqual(baseline[0], baseline[1])
        self.assertGreater(actual[0], actual[1])
        self.assertGreater(actual[2], baseline[2])
        self.assertEqual(actual[1], baseline[1])
        self.assertEqual(actual[3], 0)
        self.assertEqual(without_title.score('alpha', ids)[0], 0)

    def test_prepared_inputs_query_uniqueness_and_empty_candidates(self):
        ranker = BM25FRanker(self.index, b_title=1, b_body=1)
        ids = ['c', 'd', 'a', 'a', 'b']
        with np.errstate(all='raise'):
            expected = ranker.score('alpha', ids)
            np.testing.assert_array_equal(
                ranker.score('alpha ALPHA unknown', ids), expected,
            )
            for query in ('', 'unknown', 'a x 7'):
                np.testing.assert_array_equal(ranker.score(query, ids), np.zeros(len(ids)))
            self.assertEqual(ranker.score('alpha', []).shape, (0,))
            self.assertEqual(expected[0], 0)
            self.assertEqual(expected[2], expected[3])

    def test_invalid_parameters_are_rejected(self):
        for name, values in (
            ('k1', [0, -1, float('nan'), float('inf')]),
            ('b_title', [-0.1, 1.1, float('nan'), float('inf')]),
            ('b_body', [-0.1, 1.1, float('nan'), float('inf')]),
            ('title_weight', [-1, float('nan'), float('inf')]),
        ):
            for value in values:
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    BM25FRanker(self.index, **{name: value})



if __name__ == '__main__':
    unittest.main()
