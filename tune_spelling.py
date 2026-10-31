#!/usr/bin/env python
"""Evaluate corpus-only spelling correction against frozen BM25F."""

import argparse
import csv
import itertools
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from solution import (
    BM25FRanker, FieldIndex, iter_field_docs, read_qrels, read_queries,
    validation_query_ids,
)
from spelling import CorpusSpeller
from tune_bm25f import ndcg, prepare_query


POLICIES = tuple(itertools.product((0, 2, 10), (5, 20)))
WEIGHTS = (0.5, 1.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--context', action='store_true', help='use a corpus bigram model')
    args = parser.parse_args()
    start = perf_counter()
    index = FieldIndex(iter_field_docs(args.data_dir / 'vkmarco-docs.tsv'))
    ranker = BM25FRanker(index)
    speller = CorpusSpeller(index.vectorizer.vocabulary_, index.df)
    queries = read_queries(args.data_dir / 'vkmarco-doctrain-queries.tsv')
    policies = [(a, b, None) for a, b in POLICIES]
    language_model = None
    if args.context:
        from spelling_language import BigramLanguageModel
        language_model = BigramLanguageModel(
            index, speller, queries.values(),
            iter_field_docs(args.data_dir / 'vkmarco-docs.tsv'),
        )
        policies = [(10, 5, penalty) for penalty in (2, 4, 8)]
    prefix = 'evaluation-spelling-context' if args.context else 'evaluation-spelling'
    qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')
    validation = validation_query_ids(qrels)
    qids = sorted(qrels)
    configurations = [(None, None, None, 0)] + [
        (*policy, weight) for policy in policies for weight in WEIGHTS
    ]
    metrics = np.zeros((len(configurations), len(qids)))
    changed = np.zeros((len(policies), len(qids)), dtype=bool)
    corrections = []
    raw_scores = []
    for column, qid in enumerate(qids):
        parts = prepare_query(ranker, queries[qid], qrels[qid])
        ids = parts[0]
        original = ranker.score(queries[qid], ids)
        metrics[0, column] = ndcg(parts, original)
        cache = {queries[qid]: original}
        for policy_number, (max_df, ratio, penalty) in enumerate(policies):
            if language_model is None:
                corrected = speller.correct(queries[qid], max_df, ratio)
            else:
                corrected = language_model.correct(
                    queries[qid], speller, max_df, ratio, penalty,
                )
            changed[policy_number, column] = corrected != queries[qid]
            if corrected not in cache:
                cache[corrected] = ranker.score(corrected, ids)
            fixed = cache[corrected]
            if corrected != queries[qid]:
                corrections.append((qid, max_df, ratio, penalty, queries[qid], corrected))
            for position, docid in enumerate(ids):
                raw_scores.append((qid, docid, max_df, ratio, penalty, original[position], fixed[position]))
            for offset, weight in enumerate(WEIGHTS):
                row = 1 + policy_number * len(WEIGHTS) + offset
                metrics[row, column] = ndcg(parts, (1 - weight) * original + weight * fixed)
        if (column + 1) % 100 == 0:
            print(f'{column + 1}/{len(qids)} queries; elapsed={perf_counter() - start:.2f}s', flush=True)

    tune = np.asarray([i for i, q in enumerate(qids) if q not in validation])
    heldout = np.asarray([i for i, q in enumerate(qids) if q in validation])
    best = int(np.argmax(metrics[:, tune].mean(axis=1)))
    folds = np.array_split(np.random.default_rng(42).permutation(tune), 5)
    oof = np.zeros(len(qids))
    selections = []
    for fold in folds:
        fitting = np.setdiff1d(tune, fold)
        choice = int(np.argmax(metrics[:, fitting].mean(axis=1)))
        oof[fold] = metrics[choice, fold] - metrics[0, fold]
        selections.append(configurations[choice])
    differences = oof[tune]
    samples = np.random.default_rng(42).integers(len(tune), size=(10000, len(tune)))
    summary = {
        'selected': configurations[best],
        'metrics': {
            name: {
                'baseline': float(metrics[0, rows].mean()),
                'selected': float(metrics[best, rows].mean()),
                'delta': float((metrics[best, rows] - metrics[0, rows]).mean()),
            }
            for name, rows in (('tune', tune), ('validation', heldout), ('all', np.arange(len(qids))))
        },
        'conditional_oof_delta': float(differences.mean()),
        'conditional_oof_bootstrap_95_ci': np.quantile(differences[samples].mean(axis=1), [.025, .975]).tolist(),
        'fold_selections': selections,
        'changed_queries': [
            {'max_df': p[0], 'ratio': p[1], 'penalty': p[2], 'count': int(changed[i].sum())}
            for i, p in enumerate(policies)
        ],
        'elapsed_seconds': perf_counter() - start,
    }
    outputs = [
        (prefix + '-grid.csv', ('MaxSourceDF', 'FrequencyRatio', 'ErrorPenalty', 'Weight', 'TuneNDCG', 'ValidationNDCG', 'AllNDCG'), [
            (*config, metrics[i, tune].mean(), metrics[i, heldout].mean(), metrics[i].mean())
            for i, config in enumerate(configurations)
        ]),
        (prefix + '-corrections.csv', ('QueryId', 'MaxSourceDF', 'FrequencyRatio', 'ErrorPenalty', 'Original', 'Corrected'), corrections),
        (prefix + '-scores.csv', ('QueryId', 'DocumentId', 'MaxSourceDF', 'FrequencyRatio', 'ErrorPenalty', 'OriginalScore', 'CorrectedScore'), raw_scores),
        (prefix + '-comparison.csv', ('QueryId', 'Split', 'BaselineNDCG', 'SelectedNDCG', 'Delta', 'ConditionalOOFDelta'), [
            (q, 'validation' if q in validation else 'tune', metrics[0, i], metrics[best, i], metrics[best, i] - metrics[0, i], oof[i] if q not in validation else '')
            for i, q in enumerate(qids)
        ]),
    ]
    for filename, header, rows in outputs:
        with open(filename, 'w', encoding='utf-8', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(header)
            writer.writerows(rows)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
