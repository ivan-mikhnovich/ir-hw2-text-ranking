#!/usr/bin/env python
"""Tune frozen-BM25F positional evidence locally without creating submissions."""

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np

from proximity_ranking import FEATURE_NAMES, build_features
from solution import (
    BM25FRanker, FieldIndex, iter_field_docs, query_metrics,
    read_qrels, read_queries, validation_query_ids,
)


WEIGHTS = (0, 0.03, 0.1, 0.3, 1, 3)
METRICS = ('exp', 'randomexp', 'linear', 'randomlinear')
PARAMETERS = {'k1': 0.9, 'b_title': 0.5, 'b_body': 0.75, 'title_weight': 2.0}


class CachedEvaluation:
    """Vectorize score combinations; cache only the small per-query metrics."""

    def __init__(self, base_scores, feature_rows, labels, documents):
        self.base_scores = np.concatenate(base_scores)
        self.features = np.concatenate(feature_rows, axis=0)
        self.offsets = np.concatenate(([0], np.cumsum([len(docs) for docs in documents])))
        self.labels = labels
        self.documents = documents
        self.cache = {}

    def metrics(self, weights, positions):
        key = tuple(float(value) for value in weights)
        if key not in self.cache:
            self.cache[key] = np.full((len(self.documents), 4), np.nan)
        result = self.cache[key]
        positions = np.asarray(positions, dtype=int)
        missing = positions[np.isnan(result[positions, 0])]
        if len(missing):
            scores = (self.base_scores if not any(key)
                      else self.base_scores + self.features @ np.asarray(key))
            for row in missing:
                start, end = self.offsets[row:row + 2]
                result[row] = query_metrics(self.labels[row], scores[start:end], self.documents[row])
        return result[positions]


def coordinate_descent(evaluation, positions, run='tune', trace=None):
    """Optimize three coordinates on the fixed grid with strict improvements."""
    positions = np.asarray(positions, dtype=int)
    if not len(positions):
        raise ValueError('Coordinate selection requires at least one query')
    weights = (0.0, 0.0, 0.0)
    objective = float(evaluation.metrics(weights, positions)[:, 0].mean())
    for pass_number in range(1, 4):
        previous = weights
        for coordinate in range(3):
            best_weights, best_score = weights, objective
            for value in WEIGHTS:
                candidate = list(weights)
                candidate[coordinate] = value
                candidate = tuple(candidate)
                score = float(evaluation.metrics(candidate, positions)[:, 0].mean())
                improves = score > best_score
                if trace is not None:
                    trace.append((run, pass_number, FEATURE_NAMES[coordinate], *candidate,
                                  len(positions), score, improves))
                if improves:
                    best_weights, best_score = candidate, score
            weights, objective = best_weights, best_score
        if weights == previous:
            break
    return weights


def bootstrap_delta(values):
    """Seed-42 paired mean interval with 10,000 memory-bounded resamples."""
    values = np.asarray(values, dtype=np.float64)
    if not len(values):
        raise ValueError('Bootstrap requires at least one paired query delta')
    rng = np.random.default_rng(42)
    means = np.empty(10_000)
    for start in range(0, len(means), 128):
        end = min(start + 128, len(means))
        indices = rng.integers(len(values), size=(end - start, len(values)))
        means[start:end] = values[indices].mean(axis=1)
    return {'mean': float(values.mean()), 'ci95': np.quantile(means, [0.025, 0.975]).tolist()}


def cross_validate(evaluation, tune_rows, query_ids, trace):
    """Repeat coordinate selection on four tune folds, never on the fifth."""
    folds = np.array_split(np.random.default_rng(42).permutation(tune_rows), 5)
    reports = []
    deltas = []
    for fold_number, heldout in enumerate(folds, 1):
        training = np.concatenate([rows for number, rows in enumerate(folds, 1)
                                   if number != fold_number])
        weights = coordinate_descent(evaluation, training, f'fold-{fold_number}', trace)
        baseline = evaluation.metrics((0, 0, 0), heldout)
        selected = evaluation.metrics(weights, heldout)
        differences = selected[:, 0] - baseline[:, 0]
        deltas.extend(differences.tolist())
        reports.append({
            'fold': fold_number,
            'weights': dict(zip(FEATURE_NAMES, weights)),
            'fit_queries': len(training),
            'heldout_queries': len(heldout),
            'fit_exp': float(evaluation.metrics(weights, training)[:, 0].mean()),
            'heldout_baseline_exp': float(baseline[:, 0].mean()),
            'heldout_selected_exp': float(selected[:, 0].mean()),
            'heldout_delta_exp': float(differences.mean()),
            'heldout_query_ids': [int(query_ids[row]) for row in heldout],
        })
    return {'seed': 42, 'folds': reports, 'out_of_fold_delta_exp': bootstrap_delta(deltas)}


def write_csv(path, columns, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('.'))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    queries = read_queries(args.data_dir / 'vkmarco-doctrain-queries.tsv')
    qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')
    query_ids = sorted(qrels)
    validation = validation_query_ids(qrels)
    tune_rows = np.array([row for row, qid in enumerate(query_ids) if qid not in validation])
    validation_rows = np.array([row for row, qid in enumerate(query_ids) if qid in validation])
    if len(tune_rows) < 5 or not len(validation_rows):
        raise ValueError('At least five tune queries and one validation query are required')
    documents = [sorted(qrels[qid]) for qid in query_ids]
    labels = [[qrels[qid][doc] for doc in docs] for qid, docs in zip(query_ids, documents)]
    corpus = args.data_dir / 'vkmarco-docs.tsv'
    base = BM25FRanker(FieldIndex(iter_field_docs(corpus)), **PARAMETERS)
    base_scores = [base.score(queries[qid], docs) for qid, docs in zip(query_ids, documents)]
    queries_by_doc = {}
    for query_id, doc_ids in zip(query_ids, documents):
        for doc_id in doc_ids:
            queries_by_doc.setdefault(doc_id, set()).add(queries[query_id])
    features = build_features(corpus, queries_by_doc, base.index)
    feature_rows = [np.asarray([features[queries[qid], doc] for doc in docs])
                    for qid, docs in zip(query_ids, documents)]
    del base, features, queries_by_doc
    gc.collect()
    write_csv(
        args.output_dir / 'evaluation-proximity-scores.csv',
        ('QueryId', 'DocumentId', 'BaseScore', *FEATURE_NAMES),
        ((qid, doc, score, *values)
         for qid, docs, scores, rows in zip(query_ids, documents, base_scores, feature_rows)
         for doc, score, values in zip(docs, scores, rows)),
    )
    evaluation = CachedEvaluation(base_scores, feature_rows, labels, documents)
    del base_scores, feature_rows
    trace = []
    weights = coordinate_descent(evaluation, tune_rows, trace=trace)
    stability = cross_validate(evaluation, tune_rows, query_ids, trace)
    # Validation metrics are computed only after both selection procedures finish.
    all_rows = np.arange(len(query_ids))
    baseline = evaluation.metrics((0, 0, 0), all_rows)
    selected = evaluation.metrics(weights, all_rows)
    splits = ['validation' if qid in validation else 'tune' for qid in query_ids]
    write_csv(
        args.output_dir / 'evaluation-proximity-comparison.csv',
        ('QueryId', 'Split', 'Candidates', *('base_' + name for name in METRICS),
         *('selected_' + name for name in METRICS), 'delta_exp', 'delta_linear'),
        ((qid, split, len(docs), *old, *new, new[0] - old[0], new[2] - old[2])
         for qid, split, docs, old, new in zip(query_ids, splits, documents, baseline, selected)),
    )
    write_csv(
        args.output_dir / 'evaluation-proximity-tuning-trace.csv',
        ('Run', 'Pass', 'Coordinate', *FEATURE_NAMES, 'FitQueries', 'FitNDCG10Exp',
         'ImprovesIncumbent'), trace,
    )
    report = {
        'bm25f_parameters': PARAMETERS,
        'weights': dict(zip(FEATURE_NAMES, weights)),
        'grid': WEIGHTS,
        'selection_rule': 'tune exponential nDCG@10; zero start, strict improvement, first grid tie',
        'feature_scale': 'sum of positive BM25 IDF for distinct known raw query tokens',
        'cross_validation': stability,
    }
    for split, rows in (('all', all_rows), ('tune', tune_rows), ('validation', validation_rows)):
        report[split] = {
            'queries': len(rows),
            'baseline': dict(zip(METRICS, baseline[rows].mean(axis=0).tolist())),
            'selected': dict(zip(METRICS, selected[rows].mean(axis=0).tolist())),
            'delta_exp': bootstrap_delta(selected[rows, 0] - baseline[rows, 0]),
            'delta_linear': bootstrap_delta(selected[rows, 2] - baseline[rows, 2]),
        }
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
