#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Homework 2. Text ranking with TF-IDF and BM25.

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


def iter_docs(path):
    """Yield DocumentId and Title + Body without retaining the corpus in memory."""
    with open(path, encoding='utf-8') as f:
        for line in f:
            fields = line.rstrip('\n').split('\t', 3)
            fields += [''] * (4 - len(fields))
            doc_id, _, title, body = fields
            yield doc_id, title + ' ' + body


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
        self.vectorizer = CountVectorizer(
            lowercase=True, token_pattern=r'(?u)\b\w\w+\b', dtype=np.float64,
        )
        doc_ids = []

        def texts():
            for doc_id, text in documents:
                doc_ids.append(doc_id)
                yield text

        self.counts = self.vectorizer.fit_transform(texts())
        self.doc_rows = {doc_id: i for i, doc_id in enumerate(doc_ids)}
        self.df = np.bincount(self.counts.indices, minlength=self.counts.shape[1])
        self.lengths = np.asarray(self.counts.sum(axis=1)).ravel()
        self.average_length = self.lengths.mean()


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
    parser = argparse.ArgumentParser(description='Lexical ranking with TF-IDF and BM25')
    parser.add_argument('--submission_file', required=True, help='output Kaggle submission CSV')
    parser.add_argument('--evaluation_file', help='output per-query training evaluation CSV')
    parser.add_argument('--method', choices=('tfidf', 'bm25'), default='bm25')
    parser.add_argument('--k1', type=float, default=0.9, help='BM25 TF saturation parameter')
    parser.add_argument('--b', type=float, default=0.5, help='BM25 length normalization parameter')
    parser.add_argument('data_dir', type=Path, help='competition data directory')
    args = parser.parse_args()
    start = timer()

    index = TextIndex(iter_docs(args.data_dir / 'vkmarco-docs.tsv'))
    ranker = TfidfRanker(index) if args.method == 'tfidf' else BM25Ranker(index, args.k1, args.b)
    print(
        f'indexed {index.counts.shape[0]} documents, '
        f'{index.counts.shape[1]} terms, {index.counts.nnz} nonzeros; '
        f'method={args.method}, elapsed={timer() - start:.3f}s',
        flush=True,
    )
    if args.evaluation_file:
        train_queries = read_queries(args.data_dir / 'vkmarco-doctrain-queries.tsv')
        train_qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')
        evaluate(ranker, train_queries, train_qrels, args.evaluation_file)

    test_queries = read_queries(args.data_dir / 'vkmarco-doceval-queries.tsv')
    with open(args.data_dir / 'objects.csv', encoding='utf-8') as f:
        objects = [(int(r['ObjectId']), int(r['QueryId']), r['DocumentId']) for r in csv.DictReader(f)]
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
