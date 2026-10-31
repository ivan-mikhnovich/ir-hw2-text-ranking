"""Select preprocessing and URL weights locally from cached real candidate scores."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from solution import query_metrics, read_qrels, validation_query_ids
from tune_url import VIEWS, WEIGHTS, bootstrap_delta, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    args = parser.parse_args()
    qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')
    with open('evaluation-preprocessing-scores.csv') as f:
        reader = csv.DictReader(f)
        modes = [key for key in reader.fieldnames if key not in ('QueryId', 'DocumentId')]
        text = {(int(row['QueryId']), row['DocumentId']): row for row in reader}
    with open('evaluation-url-scores.csv') as f:
        urls = {(int(row['QueryId']), row['DocumentId']): row for row in csv.DictReader(f)}
    assert text.keys() == urls.keys()
    qids = sorted(qrels)
    validation = validation_query_ids(qrels)
    tune = np.array([i for i, qid in enumerate(qids) if qid not in validation])
    valid = np.array([i for i, qid in enumerate(qids) if qid in validation])
    prepared = []
    baseline = []
    for qid in qids:
        docs = sorted(qrels[qid])
        keys = [(qid, doc) for doc in docs]
        labels = [qrels[qid][doc] for doc in docs]
        by_mode = {mode: np.array([float(text[key][mode]) for key in keys]) for mode in modes}
        by_url = {view: np.array([float(urls[key][column]) for key in keys])
                  for view, column in zip(VIEWS, ('FullURLScore', 'PathURLScore'))}
        prepared.append((docs, labels, by_mode, by_url))
        baseline.append(query_metrics(labels, [float(urls[key]['BaseScore']) for key in keys], docs)[0])
    blends = (0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0)
    parameters = [
        (mode, blend, view, weight)
        for mode in modes for blend in ((0.0,) if mode == 'baseline' else blends)
        for view in VIEWS for weight in WEIGHTS
    ]
    results = []
    for number, (mode, blend, view, weight) in enumerate(parameters, 1):
        results.append([
            query_metrics(
                labels, (1 - blend) * scores['baseline'] + blend * scores[mode]
                + weight * url[view], docs,
            )[0] for docs, labels, scores, url in prepared
        ])
        if number % 50 == 0:
            print(f'[{number}/{len(parameters)}] Comparing cached score mixtures', flush=True)
    results = np.asarray(results)
    baseline = np.asarray(baseline)
    winner = int(np.argmax(results[:, tune].mean(axis=1)))
    selected = parameters[winner]
    write_csv('evaluation-combination-grid.csv', ('mode', 'blend', 'view', 'weight', 'TuneNDCG10Exp'),
              [(*param, float(row[tune].mean())) for param, row in zip(parameters, results)])
    write_csv('evaluation-combination-comparison.csv',
              ('QueryId', 'Split', 'BaselineNDCG10Exp', 'SelectedNDCG10Exp', 'DeltaExp'),
              [(qid, 'validation' if qid in validation else 'tune', base, score, score - base)
               for qid, base, score in zip(qids, baseline, results[winner])])
    folds = np.array_split(np.random.default_rng(42).permutation(tune), 5)
    fold_results, oof = [], []
    for fold, heldout in enumerate(folds):
        training = np.concatenate([indices for j, indices in enumerate(folds) if j != fold])
        best = int(np.argmax(results[:, training].mean(axis=1)))
        differences = results[best, heldout] - baseline[heldout]
        oof.extend(differences)
        fold_results.append({'fold': fold, 'selected': parameters[best],
                             'delta_exp': float(differences.mean())})
    report = {'selected': dict(zip(('mode', 'blend', 'view', 'weight'), selected)),
              'grid_size': len(parameters), 'folds': fold_results,
              'out_of_fold_delta': bootstrap_delta(oof)}
    for name, indices in (('tune', tune), ('validation', valid), ('all', np.arange(len(qids)))):
        report[name] = {'baseline_exp': float(baseline[indices].mean()),
                        'selected_exp': float(results[winner, indices].mean()),
                        'delta_exp': bootstrap_delta(results[winner, indices] - baseline[indices])}
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
