#!/usr/bin/env python
"""Select BM25F on tune queries, then compare with frozen BM25 on all queries."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from solution import (
    BM25FRanker, BM25Ranker, FieldIndex, bm25f_scores, iter_field_docs,
    read_qrels, read_queries, validation_query_ids,
)


K1_GRID = (0.3, 0.6, 0.9, 1.2, 2.0)
B_TITLE_GRID = (0.0, 0.5, 1.0)
B_BODY_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)
TITLE_WEIGHT_GRID = (0.0, 1.0, 2.0, 4.0, 8.0)


def prepare_query(ranker, query, judgments):
    """Cache candidate/query-term arrays and fixed nDCG factors, not corpus scores."""
    # Stable descending score sorting below preserves this document-ID tie order.
    ids = sorted(judgments)
    labels = np.asarray([judgments[doc_id] for doc_id in ids], dtype=np.float64)
    discounts = 1 / np.log2(np.arange(min(10, len(ids))) + 2)
    normalized_gains = []
    for gains in (np.exp2(labels) - 1, labels):
        ideal = np.sort(gains)[::-1][:10] @ discounts
        normalized_gains.append(gains / ideal if ideal else np.zeros_like(gains))
    return ids, normalized_gains, discounts, ranker.prepare(query, ids)


def ndcg(prepared, scores, gain_index=0):
    """Compute nDCG with precomputed gains and deterministic document-ID ties."""
    _, gains, discounts, _ = prepared
    order = np.argsort(-np.asarray(scores), kind='stable')[:len(discounts)]
    return float(gains[gain_index][order] @ discounts)


def compare_query(qid, split, query, prepared, baseline, parameters):
    ids = prepared[0]
    baseline_scores = baseline.score(query, ids)
    field_scores = bm25f_scores(*prepared[3], *parameters)
    baseline_exp = ndcg(prepared, baseline_scores)
    field_exp = ndcg(prepared, field_scores)
    baseline_linear = ndcg(prepared, baseline_scores, 1)
    field_linear = ndcg(prepared, field_scores, 1)
    return (
        qid, split, baseline_exp, field_exp, field_exp - baseline_exp,
        baseline_linear, field_linear, field_linear - baseline_linear,
    )


def summarize(rows):
    summary = {}
    names = (
        'bm25_exp', 'bm25f_exp', 'delta_exp',
        'bm25_linear', 'bm25f_linear', 'delta_linear',
    )
    for split in ('tune', 'validation', 'all'):
        selected = [row for row in rows if split == 'all' or row[1] == split]
        summary[split] = dict(zip(
            names, np.mean([row[2:] for row in selected], axis=0).tolist(),
        ))
        summary[split]['query_count'] = len(selected)
        differences = np.asarray([row[4] for row in selected])
        summary[split]['wins_ties_losses'] = [
            int(np.sum(differences > 0)), int(np.sum(differences == 0)),
            int(np.sum(differences < 0)),
        ]
    validation = np.asarray([row[2:] for row in rows if row[1] == 'validation'])
    rng = np.random.default_rng(42)
    # Resample query pairs together for both gain definitions.
    indices = rng.integers(len(validation), size=(10000, len(validation)))
    for name, column in (('exp', 2), ('linear', 5)):
        differences = validation[:, column]
        bootstrap = differences[indices].mean(axis=1)
        summary['validation'][f'paired_bootstrap_95_ci_{name}'] = np.quantile(
            bootstrap, [0.025, 0.975],
        ).tolist()
    summary['validation']['bootstrap_seed'] = 42
    summary['validation']['bootstrap_resamples'] = 10000
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    args = parser.parse_args()
    index = FieldIndex(iter_field_docs(args.data_dir / 'vkmarco-docs.tsv'))
    queries = read_queries(args.data_dir / 'vkmarco-doctrain-queries.tsv')
    qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')
    validation = validation_query_ids(qrels)
    field_ranker = BM25FRanker(index)
    prepared = {
        qid: prepare_query(field_ranker, queries[qid], qrels[qid])
        for qid in sorted(qrels) if qid not in validation
    }

    grid = list(itertools.product(
        K1_GRID, B_TITLE_GRID, B_BODY_GRID, TITLE_WEIGHT_GRID,
    ))
    results = []
    best_parameters = None
    best_score = -np.inf
    for number, parameters in enumerate(grid, 1):
        score = float(np.mean([
            ndcg(parts, bm25f_scores(*parts[3], *parameters))
            for parts in prepared.values()
        ]))
        results.append((*parameters, score))
        # Strict improvement preserves the first grid point on exact ties.
        if score > best_score:
            best_parameters, best_score = parameters, score
        if number % 25 == 0 or number == len(grid):
            print(
                f'Grid {number}/{len(grid)}; best tune nDCG@10={best_score:.8f}',
                flush=True,
            )
    with open('evaluation-bm25f-grid.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['k1', 'b_title', 'b_body', 'title_weight', 'TuneNDCG10Exp'])
        writer.writerows(results)

    # Selection is complete before any validation candidate arrays or scores exist.
    print(f'Selected on tune only: {best_parameters}', flush=True)
    baseline = BM25Ranker(index, 0.9, 0.5)
    rows = []
    for qid in sorted(qrels):
        split = 'validation' if qid in validation else 'tune'
        parts = prepared.get(qid)
        if parts is None:
            parts = prepare_query(field_ranker, queries[qid], qrels[qid])
        rows.append(compare_query(
            qid, split, queries[qid], parts, baseline, best_parameters,
        ))
    with open('evaluation-bm25f-comparison.csv', 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow([
            'QueryId', 'Split', 'Bm25NDCG10Exp', 'Bm25fNDCG10Exp', 'DeltaExp',
            'Bm25NDCG10Linear', 'Bm25fNDCG10Linear', 'DeltaLinear',
        ])
        writer.writerows(rows)
    summary = {
        'baseline': {'k1': 0.9, 'b': 0.5},
        'selected': dict(zip(
            ('k1', 'b_title', 'b_body', 'title_weight'), best_parameters,
        )),
        'tune_selection_score': best_score,
        'grid_size': len(grid),
        **summarize(rows),
    }
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
