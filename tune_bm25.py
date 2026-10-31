#!/usr/bin/env python
"""Tune BM25 on training queries only, then compare once on validation."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from solution import (
    BM25Ranker, TextIndex, TfidfRanker, bm25_scores, iter_docs,
    query_metrics, read_qrels, read_queries, validation_query_ids,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    args = parser.parse_args()
    index = TextIndex(iter_docs(args.data_dir / 'vkmarco-docs.tsv'))
    queries = read_queries(args.data_dir / 'vkmarco-doctrain-queries.tsv')
    qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')
    validation = validation_query_ids(qrels)
    base = BM25Ranker(index)
    prepared = {}
    for qid in sorted(qrels):
        if qid not in validation:
            ids = sorted(qrels[qid])
            labels = [qrels[qid][d] for d in ids]
            prepared[qid] = (ids, labels, base.prepare(queries[qid], ids))

    grid = []
    for k1 in (0.3, 0.6, 0.9, 1.2, 1.5, 2.0, 3.0, 5.0):
        for b in (0.0, 0.25, 0.5, 0.75, 0.9, 1.0):
            values = [query_metrics(labels, bm25_scores(*parts, k1, b), ids)[0]
                      for ids, labels, parts in prepared.values()]
            score = float(np.mean(values))
            grid.append((k1, b, score))
            print(f'k1={k1:g}, b={b:g}, tune nDCG@10={score:.8f}', flush=True)
    with open('evaluation-bm25-grid.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['k1', 'b', 'TuneNDCG10Exp'])
        writer.writerows(grid)
    k1, b, best_score = max(grid, key=lambda row: row[2])
    print(f'Selected on tune only: k1={k1:g}, b={b:g}', flush=True)

    chosen = BM25Ranker(index, k1, b)
    tfidf = TfidfRanker(index)
    rows = []
    for qid in sorted(qrels):
        ids = sorted(qrels[qid])
        labels = [qrels[qid][d] for d in ids]
        bm = query_metrics(labels, chosen.score(queries[qid], ids), ids)
        tf = query_metrics(labels, tfidf.score(queries[qid], ids), ids)
        rows.append((qid, 'validation' if qid in validation else 'tune',
                     tf[0], bm[0], bm[0] - tf[0], tf[2], bm[2]))
    with open('evaluation-bm25-comparison.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['QueryId', 'Split', 'TfidfNDCG10Exp', 'Bm25NDCG10Exp',
                         'DeltaExp', 'TfidfNDCG10Linear', 'Bm25NDCG10Linear'])
        writer.writerows(rows)
    summary = {'k1': k1, 'b': b, 'tune_selection_score': best_score}
    for split in ('tune', 'validation', 'all'):
        selected = [r for r in rows if split == 'all' or r[1] == split]
        summary[split] = dict(zip(
            ('tfidf_exp', 'bm25_exp', 'delta_exp', 'tfidf_linear', 'bm25_linear'),
            np.mean([r[2:] for r in selected], axis=0).tolist(),
        ))
    differences = np.array([r[4] for r in rows if r[1] == 'validation'])
    rng = np.random.default_rng(42)
    bootstrap = rng.choice(
        differences, size=(10000, len(differences)),
    ).mean(axis=1)
    summary['validation']['paired_bootstrap_95_ci'] = np.quantile(
        bootstrap, [0.025, 0.975],
    ).tolist()
    summary['validation']['wins_ties_losses'] = [
        int(np.sum(differences > 0)), int(np.sum(differences == 0)),
        int(np.sum(differences < 0)),
    ]
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
