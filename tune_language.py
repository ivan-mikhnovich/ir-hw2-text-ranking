"""Compare classical smoothed query likelihood against frozen BM25F locally."""

import argparse
import json
from pathlib import Path

import numpy as np

from language_ranking import LanguageRanker
from solution import BM25FRanker, FieldIndex, iter_field_docs, query_metrics, read_qrels, read_queries, validation_query_ids
from tune_url import bootstrap_delta, write_csv


PARAMETERS = [('dirichlet', mu) for mu in (100, 500, 2000, 10000, 50000)] + [('jm', value) for value in (0.1, 0.3, 0.5, 0.9)]
WEIGHTS = (0, 0.03, 0.1, 0.3, 1, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    args = parser.parse_args()
    index = FieldIndex(iter_field_docs(args.data_dir / 'vkmarco-docs.tsv'))
    base = BM25FRanker(index, 0.9, 0.5, 0.75, 2)
    queries = read_queries(args.data_dir / 'vkmarco-doctrain-queries.tsv')
    qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')
    qids = sorted(qrels)
    validation = validation_query_ids(qrels)
    tune = np.array([i for i, q in enumerate(qids) if q not in validation])
    valid = np.array([i for i, q in enumerate(qids) if q in validation])
    language = LanguageRanker(index)
    prepared = []
    for qid in qids:
        docs = sorted(qrels[qid])
        prepared.append((docs, [qrels[qid][doc] for doc in docs],
                         base.score(queries[qid], docs), language.prepare(queries[qid], docs)))
    parameters, metrics, candidate_scores = [], [], []
    for model, smoothing in PARAMETERS:
        language.model, language.parameter = model, smoothing
        raw = [language.score_prepared(parts) for _, _, _, parts in prepared]
        for weight in WEIGHTS:
            parameters.append((model, smoothing, weight))
            candidate_scores.append([scores + weight * lm for (_, _, scores, _), lm in zip(prepared, raw)])
            metrics.append([query_metrics(labels, score, docs)[0]
                            for (docs, labels, _, _), score in zip(prepared, candidate_scores[-1])])
    metrics = np.asarray(metrics)
    baseline = metrics[0]
    winner = int(np.argmax(metrics[:, tune].mean(axis=1)))
    write_csv('evaluation-language-grid.csv', ('Model', 'Smoothing', 'Weight', 'TuneNDCG10Exp'),
              [(*p, float(m[tune].mean())) for p, m in zip(parameters, metrics)])
    write_csv('evaluation-language-comparison.csv',
              ('QueryId', 'Split', 'BaselineNDCG10Exp', 'SelectedNDCG10Exp', 'DeltaExp'),
              [(q, 'validation' if q in validation else 'tune', a, b, b-a)
               for q, a, b in zip(qids, baseline, metrics[winner])])
    folds = np.array_split(np.random.default_rng(42).permutation(tune), 5)
    oof, fold_results = [], []
    for fold, heldout in enumerate(folds):
        training = np.concatenate([part for j, part in enumerate(folds) if j != fold])
        selected = int(np.argmax(metrics[:, training].mean(axis=1)))
        differences = metrics[selected, heldout] - baseline[heldout]
        oof.extend(differences)
        fold_results.append({'fold': fold, 'selected': parameters[selected], 'delta_exp': float(differences.mean())})
    report = {'selected': dict(zip(('model', 'parameter', 'weight'), parameters[winner])),
              'folds': fold_results, 'out_of_fold_delta': bootstrap_delta(oof)}
    for name, positions in (('tune', tune), ('validation', valid), ('all', np.arange(len(qids)))):
        report[name] = {'baseline_exp': float(baseline[positions].mean()),
                        'selected_exp': float(metrics[winner, positions].mean()),
                        'delta_exp': bootstrap_delta(metrics[winner, positions] - baseline[positions])}
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
