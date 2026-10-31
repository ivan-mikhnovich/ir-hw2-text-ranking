#!/usr/bin/env python
"""Evaluate fixed top-20 parameter averaging without further coefficient search."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from solution import read_qrels
from tune_integrated import (
    bootstrap_delta, family_indices, metric_batch, pad_scores, prepared_scores,
)


TOP_COUNT = 20


def ensemble_scores(cache, configurations, metrics, candidates, fitting, memo):
    """Average normalized scores for the top fixed number of fitted formulas."""
    means = metrics[np.ix_(candidates, fitting)].mean(axis=1)
    choices = candidates[np.argsort(-means, kind='stable')[:TOP_COUNT]]
    aggregate = None
    for choice in choices:
        choice = int(choice)
        if choice not in memo:
            scores, scales = prepared_scores(cache, configurations[choice])
            normalized = [values / scale if scale > 0 else values for values, scale in zip(scores, scales)]
            memo[choice] = pad_scores(normalized, max(map(len, cache['doc_ids'])))
        if aggregate is None:
            aggregate = memo[choice].copy()
        else:
            aggregate += memo[choice]
    return aggregate / len(choices), choices.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    args = parser.parse_args()
    directory = args.data_dir / 'cache' / 'integrated'
    configurations = json.loads((directory / 'evaluation-integrated-configs.json').read_text())
    data = np.load(directory / 'evaluation-integrated-metrics.npz')
    metrics, query_ids = data['metrics'], data['query_ids']
    with (directory / 'evaluation-integrated-prepared.pkl').open('rb') as handle:
        cache = pickle.load(handle)
    qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')
    width = max(map(len, cache['doc_ids']))
    gains = np.zeros((len(query_ids), width))
    discounts = np.zeros((len(query_ids), 10))
    for row, (qid, ids) in enumerate(zip(query_ids, cache['doc_ids'])):
        gain = np.exp2([qrels[qid][doc] for doc in ids]) - 1
        discount = 1 / np.log2(np.arange(min(10, len(ids))) + 2)
        ideal = np.sort(gain)[::-1][:10] @ discount
        if ideal:
            gains[row, :len(ids)] = gain / ideal
        discounts[row, :len(discount)] = discount
    families = family_indices(configurations)
    memo, report, output = {}, {}, {'query_ids': query_ids}
    for family in ('joint', 'no_spelling'):
        candidates = families[family]
        report[family] = {}
        for label, rows in (('tune800', data['tune_rows']), ('all1000_conditional', np.arange(len(query_ids)))):
            folds = np.array_split(np.random.default_rng(42).permutation(rows), 5)
            oof = np.zeros(len(query_ids))
            choices_by_fold = []
            for number, held in enumerate(folds):
                fitting = np.setdiff1d(rows, held)
                scores, choices = ensemble_scores(cache, configurations, metrics, candidates, fitting, memo)
                oof[held] = metric_batch(scores[held], gains[held], discounts[held])
                choices_by_fold.append(choices)
                print(f'{number + 1}/5 {family} {label}', flush=True)
            report[family][label] = {
                'oof_ndcg': float(oof[rows].mean()),
                'vs_frozen': bootstrap_delta(oof[rows], metrics[0, rows]),
                'choices_by_fold': choices_by_fold,
            }
            output[family + '_' + label] = oof
        scores, choices = ensemble_scores(cache, configurations, metrics, candidates, data['tune_rows'], memo)
        values = metric_batch(scores, gains, discounts)
        report[family]['legacy_validation'] = bootstrap_delta(values[data['validation_rows']], metrics[0, data['validation_rows']])
        scores, choices = ensemble_scores(cache, configurations, metrics, candidates, np.arange(len(query_ids)), memo)
        report[family]['all_data_refit'] = {
            'configurations': [configurations[c] for c in choices],
            'indices': choices,
            'in_sample_ndcg': float(metric_batch(scores, gains, discounts).mean()),
        }
        output[family + '_refit_scores'] = scores
    report['protocol'] = {
        'top_count': TOP_COUNT,
        'selection': 'Equal normalized score average of top twenty formulas on fitting queries; no fitted ensemble weights.',
        'normalization': 'Each formula divided by its query-specific BM25F upper bound, with blended bounds for corrected queries.',
        'caveat': 'Follow-on conditional evaluation on previously inspected queries, not a fresh holdout.',
    }
    np.savez_compressed(directory / 'evaluation-ensemble-metrics.npz', **output)
    (directory / 'evaluation-ensemble-report.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: {name: value for name, value in v.items() if name != 'all_data_refit'} for k, v in report.items() if k != 'protocol'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
