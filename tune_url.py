"""Select URL evidence on tune queries only; never create submissions."""

import argparse
import csv
import gc
import json
from pathlib import Path

import numpy as np

from solution import (
    BM25FRanker, BM25Ranker, FieldIndex, iter_field_docs, query_metrics,
    read_qrels, read_queries, validation_query_ids,
)
from url_ranking import URLIndex, iter_url_docs


WEIGHTS = (0, 0.01, 0.03, 0.1, 0.3, 1, 3)
VIEWS = ('full', 'path')
METRICS = ('exp', 'randomexp', 'linear', 'randomlinear')


def bootstrap_delta(values):
    """Percentile interval for a mean paired query delta, in bounded batches."""
    values = np.asarray(values, dtype=float)
    rng = np.random.default_rng(42)
    means = np.empty(10000)
    for start in range(0, len(means), 100):
        indices = rng.integers(len(values), size=(100, len(values)))
        means[start:start + 100] = values[indices].mean(axis=1)
    return {'mean': float(values.mean()), 'ci95': np.quantile(means, [0.025, 0.975]).tolist()}


def write_csv(path, columns, rows):
    with Path(path).open('w', encoding='utf-8', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    args = parser.parse_args()
    queries = read_queries(args.data_dir / 'vkmarco-doctrain-queries.tsv')
    qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')
    query_ids = sorted(qrels)
    validation = validation_query_ids(qrels)
    tune_rows = np.array([i for i, qid in enumerate(query_ids) if qid not in validation])
    validation_rows = np.array([i for i, qid in enumerate(query_ids) if qid in validation])
    splits = ['validation' if qid in validation else 'tune' for qid in query_ids]
    documents = [sorted(qrels[qid]) for qid in query_ids]
    labels = [[qrels[qid][doc] for doc in docs] for qid, docs in zip(query_ids, documents)]
    corpus_path = args.data_dir / 'vkmarco-docs.tsv'
    base = BM25FRanker(FieldIndex(iter_field_docs(corpus_path)), 0.9, 0.5, 0.75, 2)
    base_scores = [base.score(queries[qid], docs) for qid, docs in zip(query_ids, documents)]
    baseline = np.array([query_metrics(y, s, d) for y, s, d in zip(labels, base_scores, documents)])
    del base
    gc.collect()
    parameters = [(view, weight) for view in VIEWS for weight in WEIGHTS]
    results = []
    candidate_rows = []
    raw_url_scores = {}
    for view in VIEWS:
        ranker = BM25Ranker(URLIndex(iter_url_docs(corpus_path), view), 0.9, 0.5)
        url_scores = [ranker.score(queries[qid], docs) for qid, docs in zip(query_ids, documents)]
        raw_url_scores[view] = url_scores
        for weight in WEIGHTS:
            metrics = np.array([
                query_metrics(y, s if weight == 0 else s + weight * u, d)
                for y, s, u, d in zip(labels, base_scores, url_scores, documents)
            ])
            results.append(metrics)
            candidate_rows.extend(
                (qid, split, view, weight, *values)
                for qid, split, values in zip(query_ids, splits, metrics)
            )
        del ranker, url_scores
        gc.collect()
    write_csv(
        'evaluation-url-scores.csv',
        ('QueryId', 'DocumentId', 'BaseScore', 'FullURLScore', 'PathURLScore'),
        ((qid, doc_id, base_score, full_score, path_score)
         for i, (qid, docs) in enumerate(zip(query_ids, documents))
         for doc_id, base_score, full_score, path_score in zip(
             docs, base_scores[i], raw_url_scores['full'][i], raw_url_scores['path'][i],
         )),
    )
    del raw_url_scores
    results = np.asarray(results)
    # np.argmax resolves ties by the first candidate in the declared fixed grid.
    selected = int(np.argmax(results[:, tune_rows, 0].mean(axis=1)))
    grid = []
    for i, (view, weight) in enumerate(parameters):
        grid.append((view, weight, *results[i, tune_rows].mean(axis=0)))
    write_csv('evaluation-url-grid.csv', ('view', 'weight', *('tune_' + m for m in METRICS)), grid)
    write_csv('evaluation-url-candidates.csv', ('query_id', 'split', 'view', 'weight', *METRICS), candidate_rows)
    chosen = results[selected]
    write_csv(
        'evaluation-url-comparison.csv',
        ('query_id', 'split', 'view', 'weight', *('base_' + m for m in METRICS),
         *('selected_' + m for m in METRICS), 'delta_exp'),
        [(qid, split, *parameters[selected], *b, *s, s[0] - b[0])
         for qid, split, b, s in zip(query_ids, splits, baseline, chosen)],
    )
    folds = np.array_split(np.random.default_rng(42).permutation(tune_rows), 5)
    fold_reports = []
    out_of_fold = []
    for fold, heldout in enumerate(folds):
        training = np.concatenate([rows for j, rows in enumerate(folds) if j != fold])
        winner = int(np.argmax(results[:, training, 0].mean(axis=1)))
        delta = results[winner, heldout, 0] - baseline[heldout, 0]
        out_of_fold.extend(delta.tolist())
        fold_reports.append({
            'fold': fold, 'view': parameters[winner][0], 'weight': parameters[winner][1],
            'training_exp': float(results[winner, training, 0].mean()),
            'heldout_exp': float(results[winner, heldout, 0].mean()),
            'baseline_exp': float(baseline[heldout, 0].mean()),
            'delta_exp': float(delta.mean()), 'queries': len(heldout),
        })
    report = {'selected': dict(zip(('view', 'weight'), parameters[selected])),
              'folds': fold_reports, 'out_of_fold_delta': bootstrap_delta(out_of_fold)}
    for split, rows in (('tune', tune_rows), ('validation', validation_rows),
                        ('all', np.arange(len(query_ids)))):
        report[split] = {
            'queries': len(rows),
            'baseline': dict(zip(METRICS, baseline[rows].mean(axis=0).tolist())),
            'selected': dict(zip(METRICS, chosen[rows].mean(axis=0).tolist())),
            'delta_exp': bootstrap_delta(chosen[rows, 0] - baseline[rows, 0]),
        }
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
