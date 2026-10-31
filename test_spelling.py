"""Check spelling boundaries and effects on actual document ranking."""

import unittest

import numpy as np

from solution import BM25FRanker, FieldIndex
from spelling import CorpusSpeller, SpellingRanker


class SpellingTests(unittest.TestCase):
    def test_each_single_edit_is_corrected(self):
        speller = CorpusSpeller({'planet': 0}, np.array([100]))
        for typo in ('plnet', 'planeet', 'plabet', 'plaent'):
            with self.subTest(typo=typo):
                self.assertEqual(speller.correct(typo), 'planet')
        self.assertEqual(speller.correct('pabnet'), 'pabnet')

    def test_common_words_numbers_and_mixed_scripts_are_preserved(self):
        speller = CorpusSpeller({'planet': 0, 'planer': 1}, np.array([100, 10]))
        self.assertEqual(speller.correct('planer'), 'planer')
        self.assertEqual(speller.correct('pl4net 1 2020 abc'), 'pl4net 1 2020 abc')
        self.assertEqual(speller.correct('p\u043banet'), 'p\u043banet')

    def test_frequency_ratio_and_deterministic_tie(self):
        speller = CorpusSpeller({'planer': 0, 'planet': 1}, np.array([10, 10]))
        self.assertEqual(speller.correct('planee', frequency_ratio=5), 'planer')
        self.assertEqual(speller.correct('planee', frequency_ratio=20), 'planee')

    def test_russian_insertion_preserves_surrounding_text(self):
        target = '\u043f\u0440\u043e\u043c\u0435\u0442\u0435\u0439'
        typo = '\u043f\u043e\u043c\u0435\u0442\u0435\u0439'
        speller = CorpusSpeller({target: 0}, np.array([30]))
        self.assertEqual(speller.correct('DK: ' + typo + '!'), 'DK: ' + target + '!')

    def test_correction_changes_actual_rank_and_zero_weight_restores_it(self):
        index = FieldIndex(iter([
            ('wrong', 'plnaet', ''), ('right', 'planet', ''),
            ('other', 'planet', 'astronomy'), ('third', 'planet', 'astronomy'),
        ]))
        base = BM25FRanker(index)
        corrected = SpellingRanker(base, frequency_ratio=2)
        ids = ['wrong', 'right']
        original = base.score('plnaet', ids)
        fixed = corrected.score('plnaet', ids)
        self.assertGreater(original[0], original[1])
        self.assertGreater(fixed[1], fixed[0])
        np.testing.assert_array_equal(
            SpellingRanker(base, frequency_ratio=2, weight=0).score('plnaet', ids),
            original,
        )

    def test_bigram_context_overrides_global_frequency(self):
        from spelling_language import BigramLanguageModel
        documents = [
            (str(i), 'planet orbit' if i < 5 else 'planer wood', '')
            for i in range(15)
        ]
        index = FieldIndex(iter(documents))
        speller = CorpusSpeller(index.vectorizer.vocabulary_, index.df)
        query = 'planez orbit'
        self.assertEqual(speller.correct(query, frequency_ratio=2), 'planer orbit')
        model = BigramLanguageModel(
            index, speller, [query], iter(documents), ratio=2,
        )
        self.assertEqual(model.correct(query, speller, 10, 2, 2), 'planet orbit')
        self.assertEqual(model.correct(query, speller, 10, 2, 100), query)
        expected = 0.5 * 1 + 0.5 * model.unigram('orbit')
        self.assertAlmostEqual(model.conditional('planet', 'orbit'), expected)


if __name__ == '__main__':
    unittest.main()
