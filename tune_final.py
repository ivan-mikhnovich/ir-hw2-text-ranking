#!/usr/bin/env python
"""Select a compact correction family and an independently tuned stem channel."""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from morphology import StemAnalyzer, normalized_bm25f_scores
from solution import BM25FRanker, FieldIndex, iter_field_docs, read_queries, read_qrels
from tune_integrated import bootstrap_delta, metric_batch, pad_scores, prepared_scores
from tune_morphology import GRID


WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)
FROZEN = (0.9, 0.5, 0.75, 2.0)
NAMES = ('k1', 'b_title', 'b_body', 'title_weight')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    args = parser.parse_args()
    source = args.data_dir / 'cache' / 'integrated'
    destination = args.data_dir / 'cache' / 'final'
    destination.mkdir(parents=True, exist_ok=True)
    configurations = json.loads((source / 'evaluation-integrated-configs.json').read_text())
    data = np.load(source / 'evaluation-integrated-metrics.npz')
    with (source / 'evaluation-integrated-prepared.pkl').open('rb') as handle:
        cache = pickle.load(handle)
    stem_data = np.load(args.data_dir / 'cache' / 'morphology' / 'evaluation-morphology-metrics.npz')
    query_ids = data['query_ids']
    np.testing.assert_array_equal(query_ids, stem_data['query_ids'])
    exact_indices = np.asarray([
        i for i, config in enumerate(configurations)
        if tuple(config[name] for name in NAMES) == FROZEN
    ])
    queries = read_queries(args.data_dir / 'vkmarco-doctrain-queries.tsv')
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
    exact_scores = {}
    for i in exact_indices:
        scores, scales = prepared_scores(cache, configurations[i])
        values = [score / scale if scale > 0 else score for score, scale in zip(scores, scales)]
        exact_scores[int(i)] = pad_scores(values, width)
    print('1/3 preparing final stem channel', flush=True)
    index = FieldIndex(iter_field_docs(args.data_dir / 'vkmarco-docs.tsv'), StemAnalyzer())
    ranker = BM25FRanker(index)
    stem_prepared = [ranker.prepare(queries[qid], ids) for qid, ids in zip(query_ids, cache['doc_ids'])]
    del ranker, index
    with (destination / 'evaluation-final-stem-prepared.pkl').open('wb') as handle:
        pickle.dump(stem_prepared, handle, protocol=pickle.HIGHEST_PROTOCOL)
    stem_scores = {}

    def fit(rows):
        exact_choice = int(exact_indices[np.argmax(data['metrics'][np.ix_(exact_indices, rows)].mean(axis=1))])
        stem_choice = int(np.argmax(stem_data['stem_metrics'][:, rows, 0].mean(axis=1)))
        if stem_choice not in stem_scores:
            values = [normalized_bm25f_scores(parts, GRID[stem_choice]) for parts in stem_prepared]
            stem_scores[stem_choice] = pad_scores(values, width)
        matrix = np.asarray([
            metric_batch((1 - w) * exact_scores[exact_choice] + w * stem_scores[stem_choice], gains, discounts)
            if 0 < w < 1 else metric_batch(exact_scores[exact_choice] if w == 0 else stem_scores[stem_choice], gains, discounts)
            for w in WEIGHTS
        ])
        weight = int(np.argmax(matrix[:, rows].mean(axis=1)))
        return exact_choice, stem_choice, WEIGHTS[weight], matrix[weight]

    report = {'protocol': {
        'exact': 'Original BM25F coefficients fixed; select among frozen baseline and fourteen all-token spelling variants.',
        'stem': 'Independently select Russian Snowball BM25F from the predeclared 240-point morphology grid.',
        'blend': 'After selecting channels on fitting queries, select stem weight from 0,.25,.5,.75,1 on the same fitting queries.',
        'evaluation': 'Five query-level outer folds seed42; old validation is descriptive, not a fresh holdout. Research/family selection is not included in bootstrap.',
        'normalization': 'Each channel divided by its query-specific BM25F upper bound; correction blends use a blended upper bound.',
    }}
    outputs = {'query_ids': query_ids}
    for label, rows in (('tune800', data['tune_rows']), ('all1000_conditional', np.arange(len(query_ids)))):
        oof = np.zeros(len(query_ids))
        oof_exact = np.zeros(len(query_ids))
        folds = []
        for held in np.array_split(np.random.default_rng(42).permutation(rows), 5):
            train = np.setdiff1d(rows, held)
            exact, stem, weight, values = fit(train)
            oof[held] = values[held]
            oof_exact[held] = data['metrics'][exact, held]
            folds.append({'exact': configurations[exact], 'stem': dict(zip(NAMES, GRID[stem])), 'stem_weight': weight, 'held_rows': held.tolist()})
        report[label] = {'ndcg': float(oof[rows].mean()), 'vs_frozen': bootstrap_delta(oof[rows], data['metrics'][0, rows]), 'vs_exact_procedure': bootstrap_delta(oof[rows], oof_exact[rows]), 'folds': folds}
        outputs[label] = oof
    exact, stem, weight, values = fit(data['tune_rows'])
    report['legacy'] = {'exact': configurations[exact], 'stem': dict(zip(NAMES, GRID[stem])), 'stem_weight': weight, 'validation': float(values[data['validation_rows']].mean())}
    exact, stem, weight, values = fit(np.arange(len(query_ids)))
    configuration = {'exact': configurations[exact], 'stem': dict(zip(NAMES, GRID[stem])), 'stem_weight': weight}
    report['refit'] = {'configuration': configuration, 'in_sample_ndcg': float(values.mean())}
    (destination / 'evaluation-final-report.json').write_text(json.dumps(report, indent=2))
    (destination / 'ranking-config.json').write_text(json.dumps(configuration, indent=2) + '\n')
    outputs['refit_scores'] = (1 - weight) * exact_scores[exact] + weight * stem_scores[stem]
    np.savez_compressed(destination / 'evaluation-final-metrics.npz', **outputs)
    print('3/3 final channel evaluation complete', flush=True)
    print(json.dumps({label: {k:v for k,v in values.items() if k != 'folds'} for label,values in report.items()}, indent=2), flush=True)


if __name__ == '__main__':
    main()
