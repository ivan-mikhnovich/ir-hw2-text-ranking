"""Exercise real Russian preprocessing and complete persistent cache reuse."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from preprocessing import TextAnalyzer, cached_preprocessed_fields
from solution import iter_field_docs


_SOURCE = (
    'a\thttps://example.org/a\t\u041a\u043e\u0448\u043a\u0430\u043c\u0438\t\u043c\u0430\u0448\u0438\u043d\u0430\u043c\u0438\n'
    'b\thttps://example.org/b\t\u0415\u043b\u043a\u0430\u043c\u0438\t\u043a\u0440\u0430\u0441\u0438\u0432\u044b\u043c\u0438\n'
)
_NORMALIZED = [
    ('a', '\u043a\u043e\u0448\u043a\u0430', '\u043c\u0430\u0448\u0438\u043d\u0430'),
    ('b', '\u0435\u043b\u043a\u0430', '\u043a\u0440\u0430\u0441\u0438\u0432\u044b\u0439'),
]


class PreprocessingCacheTests(unittest.TestCase):
    def test_real_cold_and_warm_documents_match_without_running_normalization(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'documents.tsv'
            path.write_text(_SOURCE, encoding='utf-8')
            analyzer = TextAnalyzer(lemmatize=True, normalize=True)
            cold = list(cached_preprocessed_fields(path, analyzer))
            self.assertEqual(cold, _NORMALIZED)
            with (
                patch('preprocessing.TextAnalyzer.__call__', side_effect=AssertionError('Warm cache ran analyzer')),
                patch('preprocessing.normalize_text', side_effect=AssertionError('Warm cache ran normalizer')),
                patch('preprocessing._morphology', side_effect=AssertionError('Warm cache loaded morphology')),
            ):
                warm = list(cached_preprocessed_fields(
                    path, TextAnalyzer(lemmatize=True, normalize=True),
                ))
            self.assertEqual(warm, cold)
            payload, = (path.parent / 'cache').glob('*.tsv')
            self.assertEqual(list(iter_field_docs(payload)), cold)
            for row in payload.read_text(encoding='utf-8').splitlines():
                fields = row.split('\t')
                self.assertEqual(len(fields), 4)
                self.assertEqual(fields[1], f'https://example.org/{fields[0]}')

    def test_source_content_change_invalidates_with_identical_size_and_mtime(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'documents.tsv'
            path.write_text(_SOURCE, encoding='utf-8')
            analyzer = TextAnalyzer(lemmatize=True, normalize=True)
            before = list(cached_preprocessed_fields(path, analyzer))
            original_stat = path.stat()
            changed = _SOURCE.replace(
                '\u041a\u043e\u0448\u043a\u0430\u043c\u0438',
                '\u0421\u043e\u0431\u0430\u043a\u0430\u043c',
            )
            path.write_text(changed, encoding='utf-8')
            os.utime(path, ns=(original_stat.st_atime_ns, original_stat.st_mtime_ns))
            self.assertEqual(path.stat().st_size, original_stat.st_size)
            self.assertEqual(path.stat().st_mtime_ns, original_stat.st_mtime_ns)
            after = list(cached_preprocessed_fields(path, analyzer))
            self.assertNotEqual(after, before)
            self.assertEqual(after, [
                ('a', '\u0441\u043e\u0431\u0430\u043a\u0430', '\u043c\u0430\u0448\u0438\u043d\u0430'),
                _NORMALIZED[1],
            ])
            self.assertEqual(len(list((path.parent / 'cache').glob('*.tsv'))), 1)

    def test_analyzer_mode_change_does_not_reuse_other_modes_documents(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'documents.tsv'
            path.write_text(_SOURCE, encoding='utf-8')
            lemma = list(cached_preprocessed_fields(
                path, TextAnalyzer(lemmatize=True, normalize=True),
            ))
            plain = list(cached_preprocessed_fields(
                path, TextAnalyzer(normalize=True),
            ))
            self.assertEqual(lemma, _NORMALIZED)
            self.assertEqual(plain, [
                ('a', '\u043a\u043e\u0448\u043a\u0430\u043c\u0438', '\u043c\u0430\u0448\u0438\u043d\u0430\u043c\u0438'),
                ('b', '\u0435\u043b\u043a\u0430\u043c\u0438', '\u043a\u0440\u0430\u0441\u0438\u0432\u044b\u043c\u0438'),
            ])
            self.assertEqual(list(cached_preprocessed_fields(
                path, TextAnalyzer(lemmatize=True, normalize=True),
            )), lemma)

    def test_interrupted_first_build_cannot_publish_partial_documents(self):
        class InterruptedAnalyzer(TextAnalyzer):
            def __init__(self):
                super().__init__(lemmatize=True, normalize=True)
                self.calls = 0

            def __call__(self, text):
                result = super().__call__(text)
                self.calls += 1
                if self.calls == 3:
                    raise KeyboardInterrupt('Interrupt after the first complete document')
                return result

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'documents.tsv'
            path.write_text(_SOURCE, encoding='utf-8')
            with self.assertRaises(KeyboardInterrupt):
                list(cached_preprocessed_fields(path, InterruptedAnalyzer()))
            self.assertEqual(list((path.parent / 'cache').iterdir()), [])
            rebuilt = list(cached_preprocessed_fields(
                path, TextAnalyzer(lemmatize=True, normalize=True),
            ))
            self.assertEqual(rebuilt, _NORMALIZED)

    def test_truncated_payload_is_rebuilt_instead_of_reused(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'documents.tsv'
            path.write_text(_SOURCE, encoding='utf-8')
            analyzer = TextAnalyzer(lemmatize=True, normalize=True)
            self.assertEqual(list(cached_preprocessed_fields(path, analyzer)), _NORMALIZED)
            payload, = (path.parent / 'cache').glob('*.tsv')
            first_row = payload.read_bytes().splitlines(keepends=True)[0]
            payload.write_bytes(first_row)
            self.assertEqual(list(cached_preprocessed_fields(path, analyzer)), _NORMALIZED)
            self.assertEqual(list(iter_field_docs(payload)), _NORMALIZED)


if __name__ == '__main__':
    unittest.main()
