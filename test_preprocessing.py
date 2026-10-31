"""Check baseline compatibility, real Russian morphology, and ranking consumers."""

from pathlib import Path
import re
import tempfile
import unittest

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from preprocessing import PreprocessedRanker, TextAnalyzer, iter_preprocessed_fields
from solution import BM25FRanker, FieldIndex
from tune_preprocessing import VARIANTS, cross_validate, metric_arrays


class TextAnalyzerTests(unittest.TestCase):
    def test_baseline_matches_vectorizer_including_accents_and_scripts(self):
        texts = [
            'One A a_ b2 123 _ab foo-bar',
            '\u041a\u041e\u0428\u041a\u0410 \u0439\u043e\u0434 \u0451\u043b\u043a\u0430',
            '\u043c\u0430\u0301\u043c\u0430 \u043c\u0430\u0438\u0306',
            'x\nUPPER\tword', '',
        ]
        baseline = CountVectorizer().build_analyzer()
        for text in texts:
            with self.subTest(text=text):
                self.assertEqual(TextAnalyzer()(text), baseline(text))
                self.assertEqual(TextAnalyzer()(text), re.findall(r'(?u)\b\w\w+\b', text.lower()))

    def test_normalization_folds_yo_and_accents_but_preserves_short_i(self):
        text = (
            '\u0401\u043b\u043a\u0430 \u0435\u0308\u043b\u043a\u0430 '
            '\u0440\u0430\u0301\u0439 \u043c\u0430\u0438\u0306 \u0439\u043e\u0434'
        )
        self.assertEqual(TextAnalyzer(normalize=True)(text), [
            '\u0435\u043b\u043a\u0430', '\u0435\u043b\u043a\u0430',
            '\u0440\u0430\u0439', '\u043c\u0430\u0439', '\u0439\u043e\u0434',
        ])
        self.assertEqual(TextAnalyzer()('\u0401\u043b\u043a\u0430'), ['\u0451\u043b\u043a\u0430'])
        self.assertNotEqual(TextAnalyzer()(text), TextAnalyzer(normalize=True)(text))

    def test_real_noun_and_adjective_inflections(self):
        analyzer = TextAnalyzer(lemmatize=True, normalize=True)
        self.assertEqual(
            analyzer('\u043a\u043e\u0448\u043a\u0430\u043c\u0438 \u043c\u0430\u0448\u0438\u043d\u0430\u043c\u0438 \u043a\u0440\u0430\u0441\u0438\u0432\u044b\u043c\u0438'),
            ['\u043a\u043e\u0448\u043a\u0430', '\u043c\u0430\u0448\u0438\u043d\u0430', '\u043a\u0440\u0430\u0441\u0438\u0432\u044b\u0439'],
        )

    def test_pos_heuristic_keeps_content_and_nonfunction_classes(self):
        text = (
            '\u0431\u0435\u0437 \u0438\u043b\u0438 \u0436\u0435 \u044d\u0445 '
            '\u043a\u043e\u0448\u043a\u0430\u043c\u0438 \u043a\u0440\u0430\u0441\u0438\u0432\u044b\u043c\u0438 '
            '\u043e\u043d\u0438 \u043e\u0447\u0435\u043d\u044c'
        )
        stop = TextAnalyzer(remove_stopwords=True, normalize=True)
        self.assertEqual(stop(text), [
            '\u043a\u043e\u0448\u043a\u0430\u043c\u0438', '\u043a\u0440\u0430\u0441\u0438\u0432\u044b\u043c\u0438',
            '\u043e\u043d\u0438', '\u043e\u0447\u0435\u043d\u044c',
        ])
        combined = TextAnalyzer(lemmatize=True, remove_stopwords=True, normalize=True)
        self.assertEqual(combined(text), [
            '\u043a\u043e\u0448\u043a\u0430', '\u043a\u0440\u0430\u0441\u0438\u0432\u044b\u0439',
            '\u043e\u043d\u0438', '\u043e\u0447\u0435\u043d\u044c',
        ])


    def test_callable_count_vectorizer_consumer_matches_query_inflections(self):
        analyzer = TextAnalyzer(lemmatize=True, normalize=True)
        vectorizer = CountVectorizer(analyzer=analyzer)
        counts = vectorizer.fit_transform([
            '\u043a\u043e\u0448\u043a\u0430\u043c\u0438', '\u043c\u0430\u0448\u0438\u043d\u0430\u043c\u0438',
        ])
        query = vectorizer.transform(['\u043a\u043e\u0448\u043a\u0438'])
        np.testing.assert_array_equal((counts @ query.T).toarray().ravel(), [1, 0])


class PreprocessingConsumerTests(unittest.TestCase):

    def test_real_bm25f_query_document_normalization_consistency(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'docs.tsv'
            path.write_text(
                'a\tu\t\u041a\u043e\u0448\u043a\u0430\u043c\u0438\t\u043a\u043e\u0448\u043a\u0430\u043c\u0438\n'
                'b\tu\t\u041c\u0430\u0448\u0438\u043d\u0430\u043c\u0438\t\u043c\u0430\u0448\u0438\u043d\u0430\u043c\u0438\n',
                encoding='utf-8',
            )
            analyzer = TextAnalyzer(lemmatize=True, normalize=True)
            index = FieldIndex(iter_preprocessed_fields(path, analyzer))
            ranker = PreprocessedRanker(BM25FRanker(index), analyzer)
            first = ranker.score('\u043a\u043e\u0448\u043a\u0438', ['b', 'a'])
            other = ranker.score('\u043a\u043e\u0448\u043a\u0430\u043c\u0438', ['b', 'a'])
            np.testing.assert_array_equal(first, other)
            self.assertEqual(first[0], 0)
            self.assertGreater(first[1], 0)


    def test_cross_validation_selection_depends_only_on_tune_arrays(self):
        metrics = np.zeros((10, 5, 4))
        metrics[:, 0, 0] = 0.2
        metrics[:, 2, 0] = 0.8
        report = cross_validate(metrics, list(range(10)))
        self.assertEqual(report['selection_counts'], {'lemma': 5})
        held_out = [qid for fold in report['folds'] for qid in fold['holdout_query_ids']]
        self.assertEqual(sorted(held_out), list(range(10)))
        self.assertAlmostEqual(report['out_of_fold_selected_delta_exp'], 0.6)
        for fold in report['folds']:
            self.assertEqual(fold['fit_query_count'], 8)
            self.assertEqual(fold['holdout_query_count'], 2)

    def test_metric_arrays_do_not_inspect_unspecified_validation_labels(self):
        raw = {name: [np.asarray([1.0]), np.asarray([1.0])] for name in VARIANTS}
        metrics = metric_arrays(raw, {1: {'a': 1}}, [1, 2], [['a'], ['b']], [0])
        self.assertEqual(metrics.shape, (1, 5, 4))
        np.testing.assert_array_equal(metrics[0, :, 0], np.ones(5))


if __name__ == '__main__':
    unittest.main()
