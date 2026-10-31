"""Refit frozen model structure on all labeled queries; report training scores only."""

import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np

from solution import BM25FRanker, FieldIndex, bm25f_scores, iter_field_docs, read_qrels, read_queries
from tune_bm25f import K1_GRID, B_TITLE_GRID, B_BODY_GRID, TITLE_WEIGHT_GRID, prepare_query, ndcg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data_dir', type=Path)
    parser.add_argument('--proximity-weights', type=float, nargs=3, default=(0, 0, 0))
    args = parser.parse_args()
    index = FieldIndex(iter_field_docs(args.data_dir / 'vkmarco-docs.tsv'))
    baseline = BM25FRanker(index, 0.9, 0.5, 0.75, 2)
    queries = read_queries(args.data_dir / 'vkmarco-doctrain-queries.tsv')
    qrels = read_qrels(args.data_dir / 'vkmarco-doctrain-qrels.tsv')
    prepared = {qid: prepare_query(baseline, queries[qid], qrels[qid]) for qid in sorted(qrels)}
    bonus = {qid: np.zeros(len(parts[0])) for qid, parts in prepared.items()}
    if any(args.proximity_weights):
        from proximity_ranking import build_features

        by_doc = {}
        for qid, judgments in qrels.items():
            for doc in judgments:
                by_doc.setdefault(doc, set()).add(queries[qid])
        features = build_features(args.data_dir / 'vkmarco-docs.tsv', by_doc, index)
        bonus = {qid: np.array([features[(queries[qid], doc)] for doc in parts[0]]) @ args.proximity_weights
                 for qid, parts in prepared.items()}
    grid = list(itertools.product(K1_GRID, B_TITLE_GRID, B_BODY_GRID, TITLE_WEIGHT_GRID))
    results, best, best_score = [], None, -np.inf
    for number, parameters in enumerate(grid, 1):
        values = [ndcg(parts, bm25f_scores(*parts[3], *parameters) + bonus[qid])
                  for qid, parts in prepared.items()]
        score = float(np.mean(values))
        results.append((*parameters, score))
        if score > best_score:
            best, best_score = parameters, score
        if number % 25 == 0 or number == len(grid):
            print(f'[{number}/{len(grid)}] Final refit; training nDCG@10={best_score:.8f}', flush=True)
    with open('evaluation-final-refit-grid.csv', 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['k1', 'b_title', 'b_body', 'title_weight', 'TrainingNDCG10Exp'])
        writer.writerows(results)
    print(json.dumps({'fit_query_count': len(prepared), 'score_type': 'training_not_holdout',
                      'selected': dict(zip(('k1', 'b_title', 'b_body', 'title_weight'), best)),
                      'proximity_weights': args.proximity_weights,
                      'training_ndcg10_exp': best_score}, indent=2), flush=True)


if __name__ == '__main__':
    main()
