#!/usr/bin/env python
"""Compare independently tuned exact/stem BM25F and query-normalized blends.

Run with: uv run --locked python tune_morphology.py data
All selection uses query-level folds; the legacy 800/200 report fits only 800.
Final all-query refits are candidate scores, not unbiased quality estimates.
"""

import argparse
import gc
import itertools
import json
from pathlib import Path
import resource
import time

import numpy as np

from morphology import StemAnalyzer
from solution import (
    BM25FRanker, FieldIndex, bm25f_scores, iter_field_docs, read_qrels,
    read_queries, validation_query_ids,
)
from text_processing import WordAnalyzer
from tune_bm25f import ndcg, prepare_query


PARAMETER_NAMES = ('k1', 'b_title', 'b_body', 'title_weight')
GRID = tuple(itertools.product(
    (0.3, 0.9, 1.8, 3.0), (0.0, 0.5, 1.0),
    (0.25, 0.5, 0.75, 1.0), (1.0, 2.0, 4.0, 8.0, 16.0),
))
WEIGHTS = np.asarray((0.0, 0.25, 0.5, 0.75, 1.0))
FROZEN = (0.9, 0.5, 0.75, 2.0)


def parameter_dict(index):
    return dict(zip(PARAMETER_NAMES, GRID[index]))


def metrics_for_scores(prepared, scores, offsets):
    """Return exponential and linear nDCG for concatenated candidate scores."""
    return np.asarray([
        [ndcg(parts, scores[start:end], gain) for gain in (0, 1)]
        for parts, start, end in zip(prepared, offsets[:-1], offsets[1:])
    ])


def prepare_channel(data_dir, query_ids, queries, qrels, analyzer, name):
    started = time.monotonic()
    index = FieldIndex(iter_field_docs(data_dir / 'vkmarco-docs.tsv'), analyzer)
    ranker = BM25FRanker(index)
    prepared = [prepare_query(ranker, queries[qid], qrels[qid]) for qid in query_ids]
    report = {
        'documents': index.counts.shape[0], 'vocabulary': index.counts.shape[1],
        'nonzeros': index.counts.nnz,
        'index_and_prepare_seconds': time.monotonic() - started,
    }
    print(f'{name}: {json.dumps(report)}', flush=True)
    del ranker, index
    gc.collect()
    return prepared, report


def score_grid(prepared, offsets, name):
    """Keep normalized candidate scores to fit blends without reindexing."""
    scores = np.empty((len(GRID), int(offsets[-1])), dtype=np.float64)
    metrics = np.empty((len(GRID), len(prepared), 2), dtype=np.float64)
    idf_sums = np.asarray([float(parts[3][2].sum()) for parts in prepared])
    for number, parameters in enumerate(GRID):
        for query_number, (parts, start, end) in enumerate(zip(
            prepared, offsets[:-1], offsets[1:],
        )):
            values = bm25f_scores(*parts[3], *parameters)
            metrics[number, query_number] = [ndcg(parts, values, g) for g in (0, 1)]
            denominator = (parameters[0] + 1) * idf_sums[query_number]
            scores[number, start:end] = values / denominator if denominator > 0 else values
        if (number + 1) % 40 == 0 or number + 1 == len(GRID):
            print(f'{name} [{number + 1}/{len(GRID)}]', flush=True)
    return scores, metrics, idf_sums


def choose(metrics, train):
    """First grid point wins exact ties, including all-zero training metrics."""
    return int(np.argmax(metrics[:, train, 0].mean(axis=1)))


def fit_blend(exact_scores, stem_scores, prepared, offsets, train):
    matrix = np.asarray([
        metrics_for_scores(prepared, (1 - w) * exact_scores + w * stem_scores, offsets)
        for w in WEIGHTS
    ])
    return choose(matrix, train), matrix


def means(metrics, mask):
    values = metrics[mask].mean(axis=0)
    return {'ndcg10_exp': float(values[0]), 'ndcg10_linear': float(values[1])}


def conditional_comparison(first, second, mask):
    differences = first[mask, 0] - second[mask, 0]
    rng = np.random.default_rng(42)
    # Batches bound memory and preserve the deterministic bootstrap sequence.
    boot = np.concatenate([
        differences[rng.integers(len(differences), size=(250, len(differences)))].mean(axis=1)
        for _ in range(40)
    ])
    return {
        'delta_exp': float(differences.mean()),
        'paired_bootstrap_95_ci_exp': np.quantile(boot, (0.025, 0.975)).tolist(),
        'wins_ties_losses': [
            int(np.sum(differences > 0)), int(np.sum(differences == 0)),
            int(np.sum(differences < 0)),
        ],
        'bootstrap_seed': 42, 'bootstrap_resamples': 10000,
        'conditional_on_fitted_fold_models': True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--output_dir', type=Path)
    args = parser.parse_args()
    started = time.monotonic()
    output_dir = args.output_dir or args.data_dir / 'cache' / 'morphology'
    output_dir.mkdir(parents=True, exist_ok=True)
    queries = read_queries(args.data_dir / 'vkmarco-doctrain-queries.tsv')
    qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')
    query_ids = np.asarray(sorted(qrels), dtype=np.int64)
    offsets = np.asarray([0, *np.cumsum([len(qrels[qid]) for qid in query_ids])])
    document_ids = np.asarray([doc for qid in query_ids for doc in sorted(qrels[qid])])
    validation_ids = validation_query_ids(qrels)
    validation = np.asarray([qid in validation_ids for qid in query_ids])
    all_queries = np.ones(len(query_ids), dtype=bool)
    fold_ids = np.empty(len(query_ids), dtype=np.int64)
    for fold, held_out in enumerate(np.array_split(
        np.random.default_rng(42).permutation(len(query_ids)), 5,
    )):
        fold_ids[held_out] = fold

    raw_prepared, raw_report = prepare_channel(
        args.data_dir, query_ids, queries, qrels, WordAnalyzer('baseline'), 'frozen_raw',
    )
    raw_scores = np.concatenate([bm25f_scores(*parts[3], *FROZEN) for parts in raw_prepared])
    raw_metrics = metrics_for_scores(raw_prepared, raw_scores, offsets)
    del raw_prepared
    exact_prepared, exact_report = prepare_channel(
        args.data_dir, query_ids, queries, qrels, WordAnalyzer('normalized'), 'exact',
    )
    exact_scores, exact_metrics, exact_idf = score_grid(exact_prepared, offsets, 'exact')
    stem_prepared, stem_report = prepare_channel(
        args.data_dir, query_ids, queries, qrels, StemAnalyzer(), 'stem',
    )
    stem_scores, stem_metrics, stem_idf = score_grid(stem_prepared, offsets, 'stem')
    del stem_prepared

    oof_exact = np.empty_like(raw_metrics)
    oof_stem = np.empty_like(raw_metrics)
    oof_blend = np.empty_like(raw_metrics)
    oof_weight_metrics = np.empty((len(WEIGHTS), len(query_ids), 2))
    oof_exact_scores = np.empty_like(raw_scores)
    oof_stem_scores = np.empty_like(raw_scores)
    oof_blend_scores = np.empty_like(raw_scores)
    fold_blend_metrics = []
    fold_choices = []
    for fold in range(5):
        train, held_out = fold_ids != fold, fold_ids == fold
        exact_choice, stem_choice = choose(exact_metrics, train), choose(stem_metrics, train)
        weight_choice, blend_metrics = fit_blend(
            exact_scores[exact_choice], stem_scores[stem_choice], exact_prepared, offsets, train,
        )
        fold_blend_metrics.append(blend_metrics)
        weight = float(WEIGHTS[weight_choice])
        oof_exact[held_out] = exact_metrics[exact_choice, held_out]
        oof_stem[held_out] = stem_metrics[stem_choice, held_out]
        oof_blend[held_out] = blend_metrics[weight_choice, held_out]
        oof_weight_metrics[:, held_out] = blend_metrics[:, held_out]
        for query_number in np.flatnonzero(held_out):
            start, end = offsets[query_number:query_number + 2]
            oof_exact_scores[start:end] = exact_scores[exact_choice, start:end]
            oof_stem_scores[start:end] = stem_scores[stem_choice, start:end]
            oof_blend_scores[start:end] = (
                (1 - weight) * exact_scores[exact_choice, start:end]
                + weight * stem_scores[stem_choice, start:end]
            )
        fold_choices.append({
            'fold': fold, 'heldout_query_ids': query_ids[held_out].tolist(),
            'exact_grid_index': exact_choice, 'stem_grid_index': stem_choice,
            'exact': parameter_dict(exact_choice), 'stem': parameter_dict(stem_choice),
            'stem_weight': weight,
            'train_exact': means(exact_metrics[exact_choice], train),
            'train_stem': means(stem_metrics[stem_choice], train),
            'train_blend': means(blend_metrics[weight_choice], train),
            'heldout_exact': means(oof_exact, held_out),
            'heldout_stem': means(oof_stem, held_out),
            'heldout_blend': means(oof_blend, held_out),
        })

    # Legacy split is descriptive: earlier experiments have inspected it already.
    legacy_exact, legacy_stem = choose(exact_metrics, ~validation), choose(stem_metrics, ~validation)
    legacy_weight, legacy_blend_metrics = fit_blend(
        exact_scores[legacy_exact], stem_scores[legacy_stem], exact_prepared, offsets, ~validation,
    )
    final_exact, final_stem = choose(exact_metrics, all_queries), choose(stem_metrics, all_queries)
    final_weight, final_blend_metrics = fit_blend(
        exact_scores[final_exact], stem_scores[final_stem], exact_prepared, offsets, all_queries,
    )
    comparisons = {}
    for name, mask in (('all', all_queries), ('original_tune', ~validation), ('original_validation', validation)):
        comparisons[name] = {
            'queries': int(mask.sum()), 'fixed_raw': means(raw_metrics, mask),
            'oof_exact': means(oof_exact, mask), 'oof_stem': means(oof_stem, mask),
            'oof_blend': means(oof_blend, mask),
            'fixed_stem_weights': [
                {
                    'stem_weight': float(weight),
                    **means(oof_weight_metrics[number], mask),
                    'minus_exact': conditional_comparison(oof_weight_metrics[number], oof_exact, mask),
                }
                for number, weight in enumerate(WEIGHTS)
            ],
            'stem_minus_exact': conditional_comparison(oof_stem, oof_exact, mask),
            'blend_minus_exact': conditional_comparison(oof_blend, oof_exact, mask),
            'exact_minus_fixed_raw': conditional_comparison(oof_exact, raw_metrics, mask),
            'stem_minus_fixed_raw': conditional_comparison(oof_stem, raw_metrics, mask),
            'blend_minus_fixed_raw': conditional_comparison(oof_blend, raw_metrics, mask),
        }
    legacy = {
        'exact': parameter_dict(legacy_exact), 'stem': parameter_dict(legacy_stem),
        'stem_weight': float(WEIGHTS[legacy_weight]),
        'validation_exact': means(exact_metrics[legacy_exact], validation),
        'validation_stem': means(stem_metrics[legacy_stem], validation),
        'validation_blend': means(legacy_blend_metrics[legacy_weight], validation),
        'validation_blend_minus_exact': conditional_comparison(
            legacy_blend_metrics[legacy_weight], exact_metrics[legacy_exact], validation,
        ),
        'validation_stem_minus_exact': conditional_comparison(
            stem_metrics[legacy_stem], exact_metrics[legacy_exact], validation,
        ),
    }
    np.savez_compressed(
        output_dir / 'evaluation-morphology-metrics.npz', query_ids=query_ids,
        validation=validation, fold_ids=fold_ids, grid=np.asarray(GRID), weights=WEIGHTS,
        exact_metrics=exact_metrics, stem_metrics=stem_metrics, raw_metrics=raw_metrics,
        fold_blend_metrics=np.asarray(fold_blend_metrics),
        legacy_blend_metrics=legacy_blend_metrics, final_blend_metrics=final_blend_metrics,
        oof_exact_metrics=oof_exact, oof_stem_metrics=oof_stem, oof_blend_metrics=oof_blend,
        oof_weight_metrics=oof_weight_metrics,
    )
    final_weight_value = float(WEIGHTS[final_weight])
    np.savez_compressed(
        output_dir / 'evaluation-morphology-scores.npz', query_ids=query_ids,
        offsets=offsets, document_ids=document_ids, fold_ids=fold_ids,
        raw_scores=raw_scores, exact_query_idf=exact_idf, stem_query_idf=stem_idf,
        exact_parameters=np.asarray(GRID[final_exact]), stem_parameters=np.asarray(GRID[final_stem]),
        stem_weight=np.asarray(final_weight_value),
        exact_scores=exact_scores[final_exact], stem_scores=stem_scores[final_stem],
        exact_raw_scores=exact_scores[final_exact] * np.repeat((GRID[final_exact][0] + 1) * exact_idf, np.diff(offsets)),
        stem_raw_scores=stem_scores[final_stem] * np.repeat((GRID[final_stem][0] + 1) * stem_idf, np.diff(offsets)),
        blend_scores=(1 - final_weight_value) * exact_scores[final_exact] + final_weight_value * stem_scores[final_stem],
        oof_exact_scores=oof_exact_scores, oof_stem_scores=oof_stem_scores,
        oof_blend_scores=oof_blend_scores,
        legacy_exact_scores=exact_scores[legacy_exact], legacy_stem_scores=stem_scores[legacy_stem],
        legacy_blend_scores=(1 - WEIGHTS[legacy_weight]) * exact_scores[legacy_exact] + WEIGHTS[legacy_weight] * stem_scores[legacy_stem],
    )
    report = {
        'protocol': {
            'query_folds': 5, 'seed': 42, 'grid_size_per_channel': len(GRID),
            'gain_order_in_npz': ['exponential', 'linear'],
            'metric_array_axes': ['configuration', 'query', 'gain'],
            'fold_blend_metric_axes': ['fold', 'weight', 'query', 'gain'],
            'selection_metric': 'mean query exponential nDCG@10',
            'blend_normalization': '(k1 + 1) * sum distinct in-vocabulary query IDF',
            'selection': 'Each fold independently selects exact/stem coefficients, then blend weight on its training queries.',
            'ties': 'First grid point; score ties use ascending DocumentId.',
            'restrictions': [
                'Corpus-only Russian Snowball; no labels in token processing, stopwords, external data or lemmatization.',
                'ASCII, numbers and mixed-script tokens are normalized but never stemmed.',
                'All queries share corpus DF; query-level folds do not exclude corpus documents.',
                'Validation was inspected in earlier work; folds and CIs are conditional, not a fresh holdout.',
                'Bootstrap resamples paired query deltas without refitting or correcting family selection.',
                'Final all-query refit metrics are in-sample and must not be called held-out quality.',
                'Blend costs two lexical indexes; stemming conflates useful forms and can merge unrelated words.',
            ],
        },
        'frozen_raw': dict(zip(PARAMETER_NAMES, FROZEN)),
        'index_reports': {'raw': raw_report, 'exact': exact_report, 'stem': stem_report},
        'cross_validation': comparisons, 'fold_choices': fold_choices,
        'oof_fixed_weight_metrics': 'cross_validation.<split>.fixed_stem_weights',
        'legacy_800_200': legacy,
        'all_query_refit': {
            'exact_grid_index': final_exact, 'stem_grid_index': final_stem,
            'exact': parameter_dict(final_exact), 'stem': parameter_dict(final_stem),
            'stem_weight': final_weight_value,
            'in_sample_exact': means(exact_metrics[final_exact], all_queries),
            'in_sample_stem': means(stem_metrics[final_stem], all_queries),
            'in_sample_blend': means(final_blend_metrics[final_weight], all_queries),
        },
        'elapsed_seconds': time.monotonic() - started,
        'max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    with open(output_dir / 'evaluation-morphology-summary.json', 'w', encoding='ascii') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=True, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report, indent=2, ensure_ascii=True, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
