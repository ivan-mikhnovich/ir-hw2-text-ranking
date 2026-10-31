#!/usr/bin/env python
"""Compare five frozen-BM25F preprocessing modes without validation selection.

Morphology modes include Unicode normalization, so normalization-only is an
explicit control. POS filtering is a function-class heuristic, not a stoplist.
Processed documents are cached under data/cache with content and configuration
fingerprints. Only one field index is retained at a time. Existing metric CSV
files are recomputed rather than silently reused.
"""

import argparse
from collections import Counter
import csv
import gc
import json
from pathlib import Path
from timeit import default_timer as timer

import numpy as np

from preprocessing import TextAnalyzer, PreprocessedRanker, cached_preprocessed_fields
from solution import (
    BM25FRanker, FieldIndex, iter_field_docs, query_metrics,
    read_qrels, read_queries, validation_query_ids,
)


VARIANTS = ('baseline', 'normalization', 'lemma', 'stop', 'lemma_stop')
PARAMETERS = {'k1': 0.9, 'b_title': 0.5, 'b_body': 0.75, 'title_weight': 2.0}
BOOTSTRAP_RESAMPLES = 10_000


def analyzers():
    return {
        'baseline': TextAnalyzer(),
        'normalization': TextAnalyzer(normalize=True),
        'lemma': TextAnalyzer(lemmatize=True, normalize=True),
        'stop': TextAnalyzer(remove_stopwords=True, normalize=True),
        'lemma_stop': TextAnalyzer(lemmatize=True, remove_stopwords=True, normalize=True),
    }




def score_variant(name, documents, analyzer, queries, query_ids, candidate_ids, total_documents=None):
    """Release the large index before the next variant is constructed."""
    start = timer()
    print(f'[{VARIANTS.index(name) + 1}/{len(VARIANTS)}] Indexing {name}', flush=True)

    def tracked_documents():
        for number, document in enumerate(documents, 1):
            if number % 1_000 == 0:
                progress = f'[{number}/{total_documents}]' if total_documents else f'{number} documents;'
                print(f'{progress} Indexing {name}; elapsed={timer() - start:.1f}s', flush=True)
            yield document
    index = FieldIndex(tracked_documents())
    print(
        f'Variant {name}: {index.counts.shape[0]} documents, '
        f'{index.counts.shape[1]} terms; elapsed={timer() - start:.1f}s', flush=True,
    )
    ranker = PreprocessedRanker(BM25FRanker(index, **PARAMETERS), analyzer)
    scores = []
    for query_id, doc_ids in zip(query_ids, candidate_ids):
        scores.append(ranker.score(queries[query_id], doc_ids))
    print(f'Variant {name}: scoring complete; elapsed={timer() - start:.1f}s', flush=True)
    return scores, index.counts.shape[0]


def metric_arrays(raw_scores, qrels, query_ids, candidate_ids, positions):
    """Only positions explicitly supplied by selection/reporting are evaluated."""
    result = np.empty((len(positions), len(VARIANTS), 4))
    for row, position in enumerate(positions):
        query_id = query_ids[position]
        doc_ids = candidate_ids[position]
        labels = [qrels[query_id][doc_id] for doc_id in doc_ids]
        for column, name in enumerate(VARIANTS):
            result[row, column] = query_metrics(labels, raw_scores[name][position], doc_ids)
    return result


def cross_validate(tune_metrics, tune_ids):
    """Select independently on four folds and describe the untouched fifth fold."""
    folds = np.array_split(np.random.default_rng(42).permutation(len(tune_ids)), 5)
    exp = tune_metrics[:, :, 0]
    oof_delta = np.empty(len(tune_ids))
    reports = []
    for fold_number, holdout in enumerate(folds, 1):
        train = np.setdiff1d(np.arange(len(tune_ids)), holdout)
        winner = int(np.argmax(exp[train].mean(axis=0)))
        differences = exp[holdout, winner] - exp[holdout, 0]
        oof_delta[holdout] = differences
        reports.append({
            'fold': fold_number,
            'fit_query_count': len(train),
            'holdout_query_count': len(holdout),
            'selected': VARIANTS[winner],
            'fit_ndcg10_exp': float(exp[train, winner].mean()),
            'holdout_ndcg10_exp': float(exp[holdout, winner].mean()),
            'holdout_baseline_ndcg10_exp': float(exp[holdout, 0].mean()),
            'holdout_delta_exp': float(differences.mean()),
            'holdout_query_ids': [int(tune_ids[i]) for i in holdout],
        })
    ci = paired_bootstrap(oof_delta[:, None])[0]
    return {
        'seed': 42,
        'folds': reports,
        'selection_counts': dict(Counter(row['selected'] for row in reports)),
        'out_of_fold_selected_delta_exp': float(oof_delta.mean()),
        'out_of_fold_delta_exp_95_ci': ci,
        'selection_rule': 'highest four-fold mean exponential nDCG; baseline-first exact ties',
    }


def paired_bootstrap(differences):
    """Resample query pairs in bounded batches with a deterministic seed."""
    rng = np.random.default_rng(42)
    means = np.empty((BOOTSTRAP_RESAMPLES, differences.shape[1]))
    for start in range(0, BOOTSTRAP_RESAMPLES, 256):
        end = min(start + 256, BOOTSTRAP_RESAMPLES)
        indices = rng.integers(len(differences), size=(end - start, len(differences)))
        means[start:end] = differences[indices].mean(axis=1)
    return np.quantile(means, [0.025, 0.975], axis=0).T.tolist()


def summarize(metrics):
    """Report baseline deltas and normalization-controlled morphology contrasts."""
    summary = {'query_count': len(metrics), 'variants': {}, 'controlled_contrasts': {}}
    contrasts = (
        ('lemma_minus_normalization', 2, 1),
        ('stop_minus_normalization', 3, 1),
        ('lemma_stop_minus_normalization', 4, 1),
        ('lemma_stop_minus_lemma', 4, 2),
        ('lemma_stop_minus_stop', 4, 3),
    )
    for gain, metric in (('exp', 0), ('linear', 2)):
        values = metrics[:, :, metric]
        deltas = values - values[:, :1]
        controlled = np.column_stack([values[:, a] - values[:, b] for _, a, b in contrasts])
        interaction = values[:, 4] - values[:, 2] - values[:, 3] + values[:, 1]
        intervals = paired_bootstrap(np.column_stack((deltas, controlled, interaction)))
        for column, name in enumerate(VARIANTS):
            record = summary['variants'].setdefault(name, {})
            record[f'ndcg10_{gain}'] = float(values[:, column].mean())
            record[f'delta_{gain}'] = float(deltas[:, column].mean())
            record[f'paired_bootstrap_95_ci_{gain}'] = intervals[column]
            record[f'wins_ties_losses_{gain}'] = [
                int(np.sum(deltas[:, column] > 0)),
                int(np.sum(deltas[:, column] == 0)),
                int(np.sum(deltas[:, column] < 0)),
            ]
        for column, (name, _, _) in enumerate(contrasts):
            record = summary['controlled_contrasts'].setdefault(name, {})
            record[f'delta_{gain}'] = float(controlled[:, column].mean())
            record[f'paired_bootstrap_95_ci_{gain}'] = intervals[len(VARIANTS) + column]
        record = summary['controlled_contrasts'].setdefault('lemma_stop_interaction', {})
        record[f'delta_{gain}'] = float(interaction.mean())
        record[f'paired_bootstrap_95_ci_{gain}'] = intervals[-1]
    return summary


def write_outputs(output_dir, raw_scores, metrics, query_ids, candidate_ids, validation, selected):
    """Save all per-query metrics, selected comparison, and reusable raw scores."""
    with (output_dir / 'evaluation-preprocessing-candidates.csv').open(
        'w', encoding='utf-8', newline='',
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'Variant', 'QueryId', 'Split', 'Candidates', 'ScoreNDCG10Exp',
            'RandomExpectedNDCG10Exp', 'ScoreNDCG10Linear', 'RandomExpectedNDCG10Linear',
        ])
        for column, name in enumerate(VARIANTS):
            for row, query_id in enumerate(query_ids):
                split = 'validation' if query_id in validation else 'tune'
                writer.writerow((name, query_id, split, len(candidate_ids[row]), *metrics[row, column]))
    winner = VARIANTS.index(selected)
    with (output_dir / 'evaluation-preprocessing-comparison.csv').open(
        'w', encoding='utf-8', newline='',
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow([
            'QueryId', 'Split', 'SelectedVariant', 'BaselineNDCG10Exp',
            'SelectedNDCG10Exp', 'DeltaExp', 'BaselineNDCG10Linear',
            'SelectedNDCG10Linear', 'DeltaLinear',
        ])
        for row, query_id in enumerate(query_ids):
            baseline, chosen = metrics[row, 0], metrics[row, winner]
            writer.writerow((
                query_id, 'validation' if query_id in validation else 'tune', selected,
                baseline[0], chosen[0], chosen[0] - baseline[0],
                baseline[2], chosen[2], chosen[2] - baseline[2],
            ))
    with (output_dir / 'evaluation-preprocessing-scores.csv').open(
        'w', encoding='utf-8', newline='',
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(['QueryId', 'DocumentId', *VARIANTS])
        for row, query_id in enumerate(query_ids):
            for position, doc_id in enumerate(candidate_ids[row]):
                writer.writerow((
                    query_id, doc_id, *(float(raw_scores[name][row][position]) for name in VARIANTS),
                ))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, default=Path('.'))
    parser.add_argument('--cache-dir', type=Path, help='processed-document cache directory')
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    start = timer()
    queries = read_queries(args.data_dir / 'vkmarco-doctrain-queries.tsv')
    qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')
    query_ids = sorted(qrels)
    validation = validation_query_ids(qrels)
    tune_positions = [i for i, qid in enumerate(query_ids) if qid not in validation]
    validation_positions = [i for i, qid in enumerate(query_ids) if qid in validation]
    if len(tune_positions) < 5 or not validation_positions:
        raise ValueError('At least five tune queries and one validation query are required')
    candidate_ids = [sorted(qrels[qid]) for qid in query_ids]
    modes = analyzers()
    corpus = args.data_dir / 'vkmarco-docs.tsv'
    raw_scores = {}
    total_documents = None
    for name in VARIANTS:
        documents = (
            iter_field_docs(corpus) if name == 'baseline'
            else cached_preprocessed_fields(corpus, modes[name], args.cache_dir)
        )
        raw_scores[name], total_documents = score_variant(
            name, documents, modes[name], queries, query_ids, candidate_ids, total_documents,
        )
        gc.collect()

    # Candidate scores are stored above, but validation labels are not evaluated
    # until the final variant and five-fold selection report are frozen here.
    tune_metrics = metric_arrays(raw_scores, qrels, query_ids, candidate_ids, tune_positions)
    selected = VARIANTS[int(np.argmax(tune_metrics[:, :, 0].mean(axis=0)))]
    stability = cross_validate(tune_metrics, [query_ids[i] for i in tune_positions])
    print(f'Selected on tune only: {selected}', flush=True)
    validation_metrics = metric_arrays(
        raw_scores, qrels, query_ids, candidate_ids, validation_positions,
    )
    metrics = np.empty((len(query_ids), len(VARIANTS), 4))
    metrics[tune_positions] = tune_metrics
    metrics[validation_positions] = validation_metrics
    write_outputs(
        args.output_dir, raw_scores, metrics, query_ids, candidate_ids, validation, selected,
    )
    summary = {
        'bm25f_parameters': PARAMETERS,
        'variants': {
            name: {
                'lemmatize': modes[name].lemmatize,
                'remove_stopwords': modes[name].remove_stopwords,
                'normalize': modes[name].normalize,
            } for name in VARIANTS
        },
        'stopword_policy': 'highest-ranked original-token POS in PREP, CONJ, PRCL, INTJ; not a stoplist',
        'normalization_policy': 'NFC, remove remaining combining accents, fold yo to e; preserve short i',
        'confounding_notice': 'lemma/stop modes include normalization; use normalization-only contrasts to isolate morphology',
        'baseline_csv_reuse': 'disabled: legacy evaluation CSV has no corpus/configuration provenance',
        'selected': selected,
        'selection_metric': 'mean tune exponential nDCG@10; baseline-first exact ties',
        'cross_validation': stability,
        'bootstrap_seed': 42,
        'bootstrap_resamples': BOOTSTRAP_RESAMPLES,
        'bootstrap_caveat': 'paired descriptive intervals; no multiple-comparison or selection-bias correction',
        'validation_role': 'descriptive only, evaluated after tune-only selection; previously inspected holdout',
        'tune': summarize(tune_metrics),
        'validation': summarize(validation_metrics),
        'all': summarize(metrics),
        'elapsed_seconds': timer() - start,
    }
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
