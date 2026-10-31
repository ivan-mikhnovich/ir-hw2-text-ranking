#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Homework 2. Text ranking - TF-IDF baseline.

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


class TfidfRanker:
    """Cosine similarity with corpus-wide IDF and a shared query/document tokenizer."""

    def __init__(self, documents):
        self.vectorizer = CountVectorizer(
            lowercase=True, token_pattern=r'(?u)\b\w\w+\b', dtype=np.float64,
        )
        doc_ids = []

        def texts():
            for doc_id, text in documents:
                doc_ids.append(doc_id)
                yield text

        counts = self.vectorizer.fit_transform(texts())
        self.doc_rows = {doc_id: i for i, doc_id in enumerate(doc_ids)}
        df = np.bincount(counts.indices, minlength=counts.shape[1])
        self.idf = np.log((1 + counts.shape[0]) / (1 + df)) + 1
        self.documents = tfidf_normalize(counts, self.idf)

    def score(self, query, doc_ids):
        """Score only the supplied candidates; empty/OOV queries receive zero."""
        query_vector = tfidf_normalize(self.vectorizer.transform([query]), self.idf)
        rows = [self.doc_rows[doc_id] for doc_id in doc_ids]
        return (self.documents[rows] @ query_vector.T).toarray().ravel()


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


def evaluate(ranker, queries, qrels, output_file):
    """Save paired per-query results on a fixed 800/200 train-query split."""
    query_ids = np.asarray(sorted(qrels))
    shuffled = np.random.default_rng(42).permutation(query_ids)
    validation_ids = set(shuffled[int(0.8 * len(shuffled)):])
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
            'TfidfNDCG10Exp', 'RandomExpectedNDCG10Exp',
            'TfidfNDCG10Linear', 'RandomExpectedNDCG10Linear',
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
    parser = argparse.ArgumentParser(description='TF-IDF cosine ranking baseline')
    parser.add_argument('--submission_file', required=True, help='output Kaggle submission CSV')
    parser.add_argument('--evaluation_file', help='output per-query training evaluation CSV')
    parser.add_argument('data_dir', type=Path, help='competition data directory')
    args = parser.parse_args()
    start = timer()

    ranker = TfidfRanker(iter_docs(args.data_dir / 'vkmarco-docs.tsv'))
    print(
        f'indexed {ranker.documents.shape[0]} documents, '
        f'{ranker.documents.shape[1]} terms, {ranker.documents.nnz} nonzeros; '
        f'elapsed={timer() - start:.3f}s',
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
