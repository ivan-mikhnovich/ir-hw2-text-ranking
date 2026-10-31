#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Homework 2. Text ranking with TF-IDF, BM25, and BM25F.

Usage:
    ./solution.py --submission_file=submission.csv PATH-TO-DATA
"""

import argparse
import csv
from pathlib import Path
from timeit import default_timer as timer

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer


def read_queries(path):
    """QueryId -> QueryText."""
    queries = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            query_id, text = line.rstrip('\n').split('\t', 1)
            queries[int(query_id)] = text
    return queries


def read_qrels(path):
    """QueryId -> {DocumentId -> Label}. Row format: QueryId 0 DocumentId Label."""
    qrels = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            query_id, _, doc_id, label = line.split()
            qrels.setdefault(int(query_id), {})[doc_id] = int(label)
    return qrels


def iter_field_docs(path):
    """Yield DocumentId, Title, and Body without retaining the corpus in memory."""
    with open(path, encoding='utf-8') as f:
        for line in f:
            fields = line.rstrip('\n').split('\t', 3)
            fields += [''] * (4 - len(fields))
            doc_id, _, title, body = fields
            yield doc_id, title, body


def iter_docs(path):
    """Yield DocumentId and Title + Body without retaining the corpus in memory."""
    for doc_id, title, body in iter_field_docs(path):
        yield doc_id, title + ' ' + body


def _count_vectorizer():
    """Keep corpus fields and queries on the same baseline tokenizer."""
    return CountVectorizer(
        lowercase=True, token_pattern=r'(?u)\b\w\w+\b', dtype=np.float64,
    )


def tfidf_normalize(matrix, idf):
    """Apply raw TF times smoothed IDF, then normalize each CSR row in place."""
    for start in range(0, matrix.nnz, 1_000_000):
        end = start + 1_000_000
        matrix.data[start:end] *= idf[matrix.indices[start:end]]
    for start, end in zip(matrix.indptr[:-1], matrix.indptr[1:]):
        values = matrix.data[start:end]
        norm = np.sqrt(values @ values)
        if norm > 0:
            values /= norm
    return matrix


class TextIndex:
    """Shared token counts and corpus statistics for lexical ranking."""

    def __init__(self, documents):
        self.vectorizer = _count_vectorizer()
        doc_ids = []

        def texts():
            for doc_id, text in documents:
                doc_ids.append(doc_id)
                yield text

        self.counts = self.vectorizer.fit_transform(texts())
        self._set_statistics(doc_ids)

    def _set_statistics(self, doc_ids):
        """Derive merged document statistics from the raw sparse counts."""
        self.doc_rows = {doc_id: i for i, doc_id in enumerate(doc_ids)}
        self.df = np.bincount(self.counts.indices, minlength=self.counts.shape[1])
        self.lengths = np.asarray(self.counts.sum(axis=1)).ravel()
        self.average_length = self.lengths.mean()


class FieldIndex(TextIndex):
    """Shared merged counts plus independently normalized title and body fields."""

    def __init__(self, documents):
        self.vectorizer = _count_vectorizer()
        doc_ids = []

        def texts():
            for doc_id, title, body in documents:
                doc_ids.append(doc_id)
                yield title
                yield body

        fields = self.vectorizer.fit_transform(texts())
        self.title_counts = fields[::2].tocsr()
        self.body_counts = fields[1::2].tocsr()
        del fields
        self.counts = self.title_counts + self.body_counts
        self._set_statistics(doc_ids)
        self.title_lengths = np.asarray(self.title_counts.sum(axis=1)).ravel()
        self.body_lengths = np.asarray(self.body_counts.sum(axis=1)).ravel()
        self.title_average_length = self.title_lengths.mean()
        self.body_average_length = self.body_lengths.mean()


class TfidfRanker:
    """Cosine similarity with corpus-wide IDF and a shared query/document tokenizer."""

    def __init__(self, index):
        self.index = index
        self.idf = np.log((1 + index.counts.shape[0]) / (1 + index.df)) + 1
        self.documents = tfidf_normalize(index.counts.copy(), self.idf)

    def score(self, query, doc_ids):
        """Score only the supplied candidates; empty/OOV queries receive zero."""
        query_vector = tfidf_normalize(self.index.vectorizer.transform([query]), self.idf)
        rows = [self.index.doc_rows[doc_id] for doc_id in doc_ids]
        return (self.documents[rows] @ query_vector.T).toarray().ravel()


def bm25_scores(frequencies, idf, relative_lengths, k1, b):
    """Sum BM25 contributions over distinct query terms, without query-TF weights."""
    normalization = k1 * (1 - b + b * relative_lengths[:, None])
    weights = np.divide(
        frequencies * (k1 + 1), frequencies + normalization,
        out=np.zeros_like(frequencies), where=frequencies > 0,
    )
    return weights @ idf


class BM25Ranker:
    """Own BM25 formula with positive Robertson IDF and raw document lengths."""

    def __init__(self, index, k1=0.9, b=0.5):
        if not np.isfinite(k1) or k1 <= 0:
            raise ValueError('k1 must be finite and positive')
        if not np.isfinite(b) or not 0 <= b <= 1:
            raise ValueError('b must be finite and between zero and one')
        self.index = index
        self.k1, self.b = k1, b
        n = index.counts.shape[0]
        self.idf = np.log1p((n - index.df + 0.5) / (index.df + 0.5))

    def prepare(self, query, doc_ids):
        """Extract only query-term frequencies for the supplied candidates."""
        terms = self.index.vectorizer.transform([query]).indices
        rows = [self.index.doc_rows[doc_id] for doc_id in doc_ids]
        frequencies = self.index.counts[rows][:, terms].toarray()
        return frequencies, self.idf[terms], self.index.lengths[rows] / self.index.average_length

    def score(self, query, doc_ids):
        """Score candidates without retrieving or materializing all corpus scores."""
        return bm25_scores(*self.prepare(query, doc_ids), self.k1, self.b)


def bm25f_scores(
    title_tf, body_tf, idf, title_relative_lengths, body_relative_lengths,
    k1, b_title, b_body, title_weight,
):
    """Normalize fields, combine weighted TF, then apply BM25 saturation once."""
    title_normalization = 1 - b_title + b_title * title_relative_lengths[:, None]
    body_normalization = 1 - b_body + b_body * body_relative_lengths[:, None]
    frequencies = np.divide(
        title_tf, title_normalization,
        out=np.zeros_like(title_tf), where=title_tf > 0,
    )
    frequencies *= title_weight
    frequencies += np.divide(
        body_tf, body_normalization,
        out=np.zeros_like(body_tf), where=body_tf > 0,
    )
    weights = frequencies * (k1 + 1)
    weights /= frequencies + k1
    return weights @ idf


class BM25FRanker:
    """Own BM25F formula using merged document frequencies and distinct query terms."""

    def __init__(self, index, k1=0.9, b_title=0.5, b_body=0.75, title_weight=2.0):
        if not np.isfinite(k1) or k1 <= 0:
            raise ValueError('k1 must be finite and positive')
        for name, value in (('b_title', b_title), ('b_body', b_body)):
            if not np.isfinite(value) or not 0 <= value <= 1:
                raise ValueError(f'{name} must be finite and between zero and one')
        if not np.isfinite(title_weight) or title_weight < 0:
            raise ValueError('title_weight must be finite and nonnegative')
        self.index = index
        self.k1 = k1
        self.b_title, self.b_body = b_title, b_body
        self.title_weight = title_weight
        n = index.counts.shape[0]
        self.idf = np.log1p((n - index.df + 0.5) / (index.df + 0.5))

    def prepare(self, query, doc_ids):
        """Extract candidate field TF and lengths for distinct in-vocabulary terms."""
        terms = self.index.vectorizer.transform([query]).indices
        rows = [self.index.doc_rows[doc_id] for doc_id in doc_ids]
        title_tf = self.index.title_counts[rows][:, terms].toarray()
        body_tf = self.index.body_counts[rows][:, terms].toarray()
        title_lengths = self.index.title_lengths[rows]
        body_lengths = self.index.body_lengths[rows]
        title_relative_lengths = (
            title_lengths / self.index.title_average_length
            if self.index.title_average_length else np.zeros_like(title_lengths)
        )
        body_relative_lengths = (
            body_lengths / self.index.body_average_length
            if self.index.body_average_length else np.zeros_like(body_lengths)
        )
        return title_tf, body_tf, self.idf[terms], title_relative_lengths, body_relative_lengths

    def score(self, query, doc_ids):
        """Score only the supplied candidates with combined field term frequency."""
        return bm25f_scores(
            *self.prepare(query, doc_ids),
            self.k1, self.b_title, self.b_body, self.title_weight,
        )


def query_metrics(labels, scores, doc_ids, k=10):
    """Return nDCG and expected random nDCG for exponential and linear gains."""
    labels = np.asarray(labels, dtype=np.float64)
    order = np.lexsort((np.asarray(doc_ids), -np.asarray(scores)))
    discounts = 1 / np.log2(np.arange(min(k, len(labels))) + 2)
    metrics = []
    for gains in (np.exp2(labels) - 1, labels):
        ideal = np.sort(gains)[::-1][:k] @ discounts
        dcg = gains[order[:k]] @ discounts
        random_dcg = gains.mean() * discounts.sum()
        metrics.extend((dcg / ideal, random_dcg / ideal) if ideal else (0.0, 0.0))
    return metrics


def validation_query_ids(qrels):
    """Keep the baseline's deterministic query-level 80/20 split."""
    shuffled = np.random.default_rng(42).permutation(sorted(qrels))
    return set(shuffled[int(0.8 * len(shuffled)):])


def evaluate(ranker, queries, qrels, output_file):
    """Save paired per-query results on a fixed 800/200 train-query split."""
    query_ids = sorted(qrels)
    validation_ids = validation_query_ids(qrels)
    rows = []
    for query_id in query_ids:
        doc_ids = sorted(qrels[query_id])
        scores = ranker.score(queries[query_id], doc_ids)
        metrics = query_metrics([qrels[query_id][d] for d in doc_ids], scores, doc_ids)
        split = 'validation' if query_id in validation_ids else 'tune'
        rows.append((int(query_id), split, len(doc_ids), *metrics))
    with open(output_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([
            'QueryId', 'Split', 'Candidates',
            'ScoreNDCG10Exp', 'RandomExpectedNDCG10Exp',
            'ScoreNDCG10Linear', 'RandomExpectedNDCG10Linear',
        ])
        writer.writerows(rows)
    for split in ('all', 'tune', 'validation'):
        values = [row[3:] for row in rows if split == 'all' or row[1] == split]
        exp, random_exp, linear, random_linear = np.mean(values, axis=0)
        print(
            f'{split} ({len(values)} queries): '
            f'nDCG@10 exponential={exp:.8f}, random expectation={random_exp:.8f}; '
            f'linear={linear:.8f}, random expectation={random_linear:.8f}',
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description='Lexical ranking with TF-IDF, BM25, and BM25F')
    parser.add_argument('--submission_file', required=True, help='output Kaggle submission CSV')
    parser.add_argument('--evaluation_file', help='output per-query training evaluation CSV')
    parser.add_argument('--method', choices=('tfidf', 'bm25', 'bm25f'), default='bm25f')
    parser.add_argument('--k1', type=float, default=0.9, help='BM25/BM25F TF saturation parameter')
    parser.add_argument('--b', type=float, default=0.5, help='BM25 length normalization parameter')
    parser.add_argument('--b_title', type=float, default=0.5, help='BM25F title length normalization')
    parser.add_argument('--b_body', type=float, default=0.75, help='BM25F body length normalization')
    parser.add_argument('--title_weight', type=float, default=2.0, help='BM25F title TF weight')
    parser.add_argument(
        '--preprocessing', default='baseline',
        choices=('baseline', 'normalization', 'lemma', 'stop', 'lemma_stop'),
        help='document and query normalization mode',
    )
    parser.add_argument('--url_weight', type=float, default=0.0, help='additional URL BM25 weight')
    parser.add_argument('--url_view', choices=('full', 'path'), default='path')
    parser.add_argument('--cache_dir', type=Path, help='processed-document cache directory')
    parser.add_argument(
        '--positional_weights', type=float, nargs=3, default=(0, 0, 0),
        metavar=('TITLE', 'WINDOW', 'PHRASE'),
        help='IDF-scaled coverage, proximity, and exact-phrase weights',
    )
    parser.add_argument('data_dir', type=Path, help='competition data directory')
    args = parser.parse_args()
    if any(args.positional_weights) and args.preprocessing != 'baseline':
        parser.error('positional features require baseline preprocessing')
    start = timer()
    test_queries = read_queries(args.data_dir / 'vkmarco-doceval-queries.tsv')
    with open(args.data_dir / 'objects.csv', encoding='utf-8') as f:
        objects = [(int(r['ObjectId']), int(r['QueryId']), r['DocumentId']) for r in csv.DictReader(f)]
    if args.evaluation_file:
        train_queries = read_queries(args.data_dir / 'vkmarco-doctrain-queries.tsv')
        train_qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')

    analyzer = None
    if args.preprocessing != 'baseline':
        from preprocessing import TextAnalyzer, cached_preprocessed_fields

        analyzer = TextAnalyzer(
            lemmatize=args.preprocessing in ('lemma', 'lemma_stop'),
            remove_stopwords=args.preprocessing in ('stop', 'lemma_stop'),
            normalize=True,
        )
        fields = cached_preprocessed_fields(
            args.data_dir / 'vkmarco-docs.tsv', analyzer, args.cache_dir,
        )
    else:
        fields = iter_field_docs(args.data_dir / 'vkmarco-docs.tsv')
    if args.method == 'bm25f':
        index = FieldIndex(fields)
        ranker = BM25FRanker(index, args.k1, args.b_title, args.b_body, args.title_weight)
    else:
        index = TextIndex((doc_id, title + ' ' + body) for doc_id, title, body in fields)
        ranker = TfidfRanker(index) if args.method == 'tfidf' else BM25Ranker(index, args.k1, args.b)
    if analyzer is not None:
        from preprocessing import PreprocessedRanker

        ranker = PreprocessedRanker(ranker, analyzer)
    if args.url_weight != 0:
        from url_ranking import URLIndex, URLRanker, iter_url_docs

        url_index = URLIndex(iter_url_docs(args.data_dir / 'vkmarco-docs.tsv'), args.url_view)
        ranker = URLRanker(ranker, url_index, args.url_weight)
    if any(args.positional_weights):
        from proximity_ranking import ProximityRanker, build_features

        queries_by_doc = {}
        for _, query_id, doc_id in objects:
            queries_by_doc.setdefault(doc_id, set()).add(test_queries[query_id])
        if args.evaluation_file:
            for query_id, judgments in train_qrels.items():
                for doc_id in judgments:
                    queries_by_doc.setdefault(doc_id, set()).add(train_queries[query_id])
        features = build_features(args.data_dir / 'vkmarco-docs.tsv', queries_by_doc, index)
        ranker = ProximityRanker(ranker, features, args.positional_weights)
    print(
        f'indexed {index.counts.shape[0]} documents, '
        f'{index.counts.shape[1]} terms, {index.counts.nnz} nonzeros; '
        f'method={args.method}, elapsed={timer() - start:.3f}s',
        flush=True,
    )
    if args.evaluation_file:
        evaluate(ranker, train_queries, train_qrels, args.evaluation_file)

    candidates = {}
    for object_id, query_id, doc_id in objects:
        candidates.setdefault(query_id, []).append((object_id, doc_id))
    scores = {}
    for query_id, pairs in candidates.items():
        values = ranker.score(test_queries[query_id], [doc_id for _, doc_id in pairs])
        scores.update((object_id, float(value)) for (object_id, _), value in zip(pairs, values))
    with open(args.submission_file, 'w', encoding='utf-8', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['ObjectId', 'Score'])
        writer.writerows((object_id, scores[object_id]) for object_id, _, _ in objects)
    print(f'wrote {len(objects)} scores; finished, elapsed={timer() - start:.3f}s', flush=True)


if __name__ == '__main__':
    main()
