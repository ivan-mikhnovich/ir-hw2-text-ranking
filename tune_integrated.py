#!/usr/bin/env python
"""Exhaustive corpus-only BM25F/tokenization/spelling experiment.

Predeclared search: the Cartesian product of K1, B_TITLE, B_BODY, TITLE_WEIGHT,
all/normalized tokenization, and seven correction policies. Every selection
uses the same exhaustive grid and first-grid-point tie rule. No validation
metric enters parameter selection. The historical validation set has already
been inspected in related experiments, so neither it nor conditional CV is a
fresh independent assessment. All-data selection is a refit point only.

Run: uv run --locked python tune_integrated.py data
Artifacts are ignored under data/cache/integrated/evaluation-integrated-*.
The trusted local pickle contains only prepared production scorer arrays and
query metadata; do not load pickles from untrusted sources. Recompute candidate
scores without an index using prepared_scores(cache, config). Production
scorers live in integrated_ranking.py, including load_ranker(data_dir, config).
Spelling operates on analyzer-joined query tokens. This makes normalization
consistent with the index; the existing speller/context query matcher still
requires >=2-character tokens, although corpus bigrams use the index analyzer.
"""

import argparse
import gc
import itertools
import json
import pickle
import resource
import time
from pathlib import Path

import numpy as np

from solution import (
    BM25FRanker, FieldIndex, bm25f_scores, iter_field_docs, read_qrels,
    read_queries, validation_query_ids,
)
from spelling import CorpusSpeller
from spelling_language import BigramLanguageModel
from text_processing import WordAnalyzer
from tune_bm25f import prepare_query
from integrated_ranking import PARAMETERS


K1 = (0.3, 0.6, 0.9, 1.2, 1.8, 3.0)
B_TITLE = (0.0, 0.5, 1.0)
B_BODY = (0.25, 0.5, 0.75, 1.0)
TITLE_WEIGHT = (1.0, 2.0, 4.0, 8.0, 16.0)
POLICIES = (
    ('none', 0.0, 0.0),
    ('frequency', 0.0, 0.5), ('frequency', 0.0, 1.0),
    ('context', 2.0, 0.5), ('context', 2.0, 1.0),
    ('context', 4.0, 0.5), ('context', 4.0, 1.0),
)
FROZEN = dict(analyzer='baseline', spelling='none', penalty=0.0, weight=0.0,
              k1=0.9, b_title=0.5, b_body=0.75, title_weight=2.0)
DEFAULT_OUTPUT = Path('data/cache/integrated')


def configurations():
    """Stable grid ordering is part of the reproducible selection protocol."""
    result = [FROZEN.copy()]
    for analyzer in ('all', 'normalized'):
        for parameters in itertools.product(K1, B_TITLE, B_BODY, TITLE_WEIGHT):
            for spelling, penalty, weight in POLICIES:
                result.append(dict(
                    analyzer=analyzer, spelling=spelling, penalty=penalty,
                    weight=weight, **dict(zip(PARAMETERS, parameters)),
                ))
    return result


def variant_key(config):
    if config['spelling'] == 'context':
        return 'context' + str(int(config['penalty']))
    return config['spelling']


def corrected_queries(index, queries, documents):
    """Generate all fixed policies once, using exactly the corpus spellers."""
    analyzer = index.vectorizer.build_analyzer()
    canonical = [' '.join(analyzer(query)) for query in queries]
    speller = CorpusSpeller(index.vectorizer.vocabulary_, index.df)
    model = BigramLanguageModel(index, speller, canonical, documents, 10, 5)
    return {
        'none': list(queries),
        'frequency': [speller.correct(query, 10, 5) for query in canonical],
        'context2': [model.correct(query, speller, 10, 5, 2) for query in canonical],
        'context4': [model.correct(query, speller, 10, 5, 4) for query in canonical],
    }




def prepared_scores(cache, config):
    """Return ragged candidate scores and per-query upper-bound scale.

    For correction blends the scale is the same blend of original/corrected
    (k1+1)*sum(IDF) bounds. Candidate order is cache['doc_ids']; query order is
    cache['query_ids']. A zero scale must be treated as one when normalizing.
    """
    representation = cache['representations'][config['analyzer']]
    parameters = tuple(config[name] for name in PARAMETERS)
    original = representation['prepared']['none']
    corrected = representation['prepared'][variant_key(config)]
    scores, scales = [], []
    weight = config['weight']
    for left, right in zip(original, corrected):
        raw = bm25f_scores(*left, *parameters)
        bound = (config['k1'] + 1) * float(left[2].sum())
        if weight and right is not left:
            changed = bm25f_scores(*right, *parameters)
            raw = changed if weight == 1 else (1 - weight) * raw + weight * changed
            bound = (1 - weight) * bound + weight * (config['k1'] + 1) * float(right[2].sum())
        scores.append(raw)
        scales.append(bound)
    return scores, np.asarray(scales)


def pad_scores(scores, width):
    padded = np.full((len(scores), width), -np.inf)
    for row, values in enumerate(scores):
        padded[row, :len(values)] = values
    return padded


def metric_batch(scores, normalized_gains, discounts):
    order = np.argsort(-scores, axis=-1, kind='stable')[..., :discounts.shape[1]]
    gains = np.take_along_axis(normalized_gains, order, axis=-1)
    return (gains * discounts).sum(axis=-1)


def bootstrap_delta(left, right, seed=42):
    differences = np.asarray(left) - np.asarray(right)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(len(differences), size=(10000, len(differences)))
    return {
        'delta': float(differences.mean()),
        'paired_bootstrap_95_ci': np.quantile(differences[sampled].mean(axis=1),
                                              [0.025, 0.975]).tolist(),
        'wins_ties_losses': [int((differences > 0).sum()),
                            int((differences == 0).sum()),
                            int((differences < 0).sum())],
        'bootstrap_seed': seed, 'bootstrap_resamples': 10000,
    }


def choose(metrics, candidates, query_rows):
    means = metrics[np.ix_(candidates, query_rows)].mean(axis=1)
    return int(candidates[int(np.argmax(means))])


def family_indices(configs):
    families = {'joint': [], 'no_spelling': []}
    for analyzer in ('all', 'normalized'):
        families[analyzer + '_joint'] = []
        families[analyzer + '_no_spelling'] = []
        families[analyzer + '_spelling'] = []
    for i, config in enumerate(configs[1:], 1):
        analyzer = config['analyzer']
        families['joint'].append(i)
        families[analyzer + '_joint'].append(i)
        if config['spelling'] == 'none':
            families['no_spelling'].append(i)
            families[analyzer + '_no_spelling'].append(i)
        else:
            families[analyzer + '_spelling'].append(i)
    return {name: np.asarray(indices) for name, indices in families.items()}


def cross_validate(metrics, configs, families, rows, seed=42):
    folds = np.array_split(np.random.default_rng(seed).permutation(rows), 5)
    results = {}
    oof_scores = {}
    for name, candidates in families.items():
        oof = np.empty(len(rows))
        row_positions = {int(row): position for position, row in enumerate(rows)}
        fold_reports = []
        for number, held in enumerate(folds):
            train = np.setdiff1d(rows, held)
            selected = choose(metrics, candidates, train)
            for row in held:
                oof[row_positions[int(row)]] = metrics[selected, row]
            fold_reports.append({
                'fold': number, 'selected_index': selected,
                'parameters': configs[selected],
                'train_ndcg': float(metrics[selected, train].mean()),
                'held_ndcg': float(metrics[selected, held].mean()),
                'held_query_rows': held.tolist(),
            })
        oof_scores[name] = oof
        results[name] = {'oof_ndcg': float(oof.mean()), 'folds': fold_reports,
                         'vs_frozen': bootstrap_delta(oof, metrics[0, rows])}
    for name, report in results.items():
        control = (name.split('_')[0] + '_no_spelling'
                   if name.startswith(('all_', 'normalized_')) else 'no_spelling')
        report['vs_tuned_no_spelling'] = bootstrap_delta(oof_scores[name], oof_scores[control])
    return results, oof_scores


def summarize(metrics, configs, tune_rows, validation_rows):
    families = family_indices(configs)
    results = {}
    for name, candidates in families.items():
        selected = choose(metrics, candidates, tune_rows)
        refit = choose(metrics, candidates, np.arange(metrics.shape[1]))
        report = {'selected_index': selected, 'parameters': configs[selected],
                  'all_data_refit_index': refit, 'all_data_refit_parameters': configs[refit],
                  'all_data_refit_objective_not_independent': float(metrics[refit].mean())}
        for split, rows in (('tune', tune_rows), ('validation', validation_rows),
                            ('all', np.arange(metrics.shape[1]))):
            report[split] = {'ndcg': float(metrics[selected, rows].mean()),
                             'vs_frozen': bootstrap_delta(metrics[selected, rows], metrics[0, rows])}
        results[name] = report
    for name, report in results.items():
        control = (name.split('_')[0] + '_no_spelling'
                   if name.startswith(('all_', 'normalized_')) else 'no_spelling')
        control_index = results[control]['selected_index']
        for split, rows in (('tune', tune_rows), ('validation', validation_rows)):
            report[split]['vs_tuned_no_spelling'] = bootstrap_delta(
                metrics[report['selected_index'], rows], metrics[control_index, rows])
    cv800, oof800 = cross_validate(metrics, configs, families, tune_rows)
    cv1000, oof1000 = cross_validate(metrics, configs, families, np.arange(metrics.shape[1]))
    return results, cv800, cv1000, oof800, oof1000


def progress(message, start):
    print(f'{message}; elapsed={time.monotonic() - start:.1f}s; '
          f'max_rss_mib={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.1f}',
          flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.output_dir / 'evaluation-integrated'
    start = time.monotonic()
    configs = configurations()
    protocol = {
        'grid': {'k1': K1, 'b_title': B_TITLE, 'b_body': B_BODY,
                 'title_weight': TITLE_WEIGHT, 'policies': POLICIES,
                 'analyzers': ['all', 'normalized']},
        'selection': 'Exhaustive identical grid per fold; first ordered maximum wins.',
        'primary_metric': 'nDCG@10 exponential gains; DocumentId lexical ties',
        'folds': '5 query-level folds, numpy default_rng(42).permutation then array_split',
        'validation': 'Original deterministic 800/200; never enters selection.',
        'caveat': 'Previously inspected validation; CV conditional on experiment design, not a fresh holdout. All1000 refit objective is not independent.',
        'correction': 'Corpus-only frequency10/5 and context10/5 penalties2/4; analyzer-joined query before correction; hardcoded spelling TOKEN excludes one-character query words.',
        'normalization': 'Per-query upper bound (k1+1)*sumqueryIDF; blend bounds for correction blends.',
        'configuration_count': len(configs),
    }
    Path(str(prefix) + '-protocol.json').write_text(json.dumps(protocol, indent=2), encoding='ascii')
    Path(str(prefix) + '-configs.json').write_text(json.dumps(configs, indent=2), encoding='ascii')
    progress(f'Predeclared {len(configs)} configurations', start)
    queries = read_queries(args.data_dir / 'vkmarco-doctrain-queries.tsv')
    qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')
    query_ids = sorted(qrels)
    validation = validation_query_ids(qrels)
    tune_rows = np.asarray([i for i, qid in enumerate(query_ids) if qid not in validation])
    validation_rows = np.asarray([i for i, qid in enumerate(query_ids) if qid in validation])
    doc_ids = [sorted(qrels[qid]) for qid in query_ids]
    width = max(map(len, doc_ids))
    top = min(10, width)
    gains = np.zeros((len(query_ids), width))
    discounts = np.zeros((len(query_ids), top))
    for row, (qid, ids) in enumerate(zip(query_ids, doc_ids)):
        labels = np.asarray([qrels[qid][doc] for doc in ids])
        gain = np.exp2(labels) - 1
        discount = 1 / np.log2(np.arange(min(top, len(ids))) + 2)
        ideal = np.sort(gain)[::-1][:top] @ discount
        if ideal:
            gains[row, :len(ids)] = gain / ideal
        discounts[row, :len(discount)] = discount
    metrics = np.empty((len(configs), len(query_ids)), dtype=np.float64)
    cache = {'query_ids': query_ids, 'doc_ids': doc_ids, 'tune_rows': tune_rows,
             'validation_rows': validation_rows, 'representations': {}}
    for mode in ('baseline', 'all', 'normalized'):
        progress(f'Building {mode} index', start)
        index = FieldIndex(iter_field_docs(args.data_dir / 'vkmarco-docs.tsv'),
                           analyzer=WordAnalyzer(mode))
        ranker = BM25FRanker(index)
        texts = [queries[qid] for qid in query_ids]
        variants = ({'none': texts} if mode == 'baseline' else corrected_queries(
            index, texts, iter_field_docs(args.data_dir / 'vkmarco-docs.tsv')))
        prepared = {'none': [prepare_query(ranker, query, qrels[qid])[3]
                             for qid, query in zip(query_ids, texts)]}
        analyzer = index.vectorizer.build_analyzer()
        for variant, corrected in variants.items():
            if variant == 'none':
                continue
            prepared[variant] = [
                original if analyzer(query) == analyzer(text) else ranker.prepare(query, ids)
                for query, text, original, ids in zip(corrected, texts, prepared['none'], doc_ids)
            ]
        cache['representations'][mode] = {'prepared': prepared, 'query_texts': variants,
            'changed_query_counts': {key: sum(left is not right for left, right in zip(parts, prepared['none']))
                                     for key, parts in prepared.items()}}
        progress(f'Prepared {mode}: {cache["representations"][mode]["changed_query_counts"]}', start)
        if mode == 'baseline':
            raw, _ = prepared_scores(cache, FROZEN)
            metrics[0] = metric_batch(pad_scores(raw, width), gains, discounts)
            observed = [float(metrics[0, rows].mean()) for rows in
                        (tune_rows, validation_rows, np.arange(len(query_ids)))]
            expected = [0.6277747283, 0.6070207731, 0.6236239373]
            if not np.allclose(observed, expected, rtol=0, atol=5e-10):
                raise RuntimeError(f'Frozen baseline mismatch: {observed}')
            progress(f'Observed matching frozen baseline tune/validation/all={observed}', start)
        else:
            indices = [i for i, config in enumerate(configs) if config['analyzer'] == mode]
            for number, parameters in enumerate(itertools.product(K1, B_TITLE, B_BODY, TITLE_WEIGHT), 1):
                raw_original = [bm25f_scores(*parts, *parameters) for parts in prepared['none']]
                original = pad_scores(raw_original, width)
                matrices = {'none': original}
                for key, parts in prepared.items():
                    if key == 'none':
                        continue
                    raw = [score if left is right else bm25f_scores(*right, *parameters)
                           for left, right, score in zip(prepared['none'], parts, raw_original)]
                    matrices[key] = pad_scores(raw, width)
                block = indices[(number - 1) * len(POLICIES):number * len(POLICIES)]
                for position in block:
                    config = configs[position]
                    if config['weight'] == 0:
                        scores = original
                    elif config['weight'] == 1:
                        scores = matrices[variant_key(config)]
                    else:
                        scores = (1 - config['weight']) * original + config['weight'] * matrices[variant_key(config)]
                    metrics[position] = metric_batch(scores, gains, discounts)
                if number % 20 == 0 or number == 360:
                    progress(f'[{number}/360] {mode} exhaustive BM25F grid', start)
        del ranker, index
        gc.collect()
    with Path(str(prefix) + '-prepared.pkl').open('wb') as stream:
        pickle.dump(cache, stream, protocol=pickle.HIGHEST_PROTOCOL)
    np.savez_compressed(str(prefix) + '-metrics.npz', metrics=metrics,
                        query_ids=np.asarray(query_ids), tune_rows=tune_rows,
                        validation_rows=validation_rows)
    progress('Saved complete grid metrics and trusted prepared arrays', start)
    selections, cv800, cv1000, oof800, oof1000 = summarize(metrics, configs, tune_rows, validation_rows)
    selected_indices = sorted({0} | {report[key] for report in selections.values()
                                    for key in ('selected_index', 'all_data_refit_index')})
    offsets = np.cumsum([0] + list(map(len, doc_ids)))
    saved_scores = {'query_ids': np.asarray(query_ids), 'offsets': offsets,
                    'doc_ids': np.asarray([doc for ids in doc_ids for doc in ids])}
    for i in selected_indices:
        raw, scales = prepared_scores(cache, configs[i])
        saved_scores[f'scores_{i}'] = np.concatenate(raw)
        saved_scores[f'scales_{i}'] = scales
    for name, values in oof800.items():
        saved_scores['oof800_' + name] = values
    for name, values in oof1000.items():
        saved_scores['oof1000_' + name] = values
    np.savez_compressed(str(prefix) + '-scores.npz', **saved_scores)
    report = {'protocol': protocol,
              'frozen_baseline': {split: float(metrics[0, rows].mean())
                                  for split, rows in (('tune', tune_rows), ('validation', validation_rows),
                                                      ('all', np.arange(len(query_ids))))},
              'tune800_selections': selections, 'cv_within_tune800': cv800,
              'cv_all1000_conditional': cv1000,
              'changed_query_counts': {key: value['changed_query_counts'] for key, value in cache['representations'].items()},
              'elapsed_seconds': time.monotonic() - start,
              'max_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}
    Path(str(prefix) + '-report.json').write_text(json.dumps(report, indent=2, allow_nan=False), encoding='ascii')
    progress('Completed integrated experiment', start)
    print(json.dumps({'frozen_baseline': report['frozen_baseline'],
                      'joint_tune800': selections['joint'],
                      'no_spelling_tune800': selections['no_spelling'],
                      'joint_cv800': cv800['joint'],
                      'joint_cv1000_conditional': cv1000['joint']}, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
