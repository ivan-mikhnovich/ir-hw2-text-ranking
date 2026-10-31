"""Own query-likelihood formulas with Dirichlet or Jelinek-Mercer smoothing."""

import numpy as np


class LanguageRanker:
    """Score distinct known query terms, dropping query-only log constants."""

    def __init__(self, index, model='dirichlet', parameter=2000):
        if model not in ('dirichlet', 'jm'):
            raise ValueError('model must be dirichlet or jm')
        if not np.isfinite(parameter) or parameter <= 0 or (model == 'jm' and parameter >= 1):
            raise ValueError('mu must be positive; Jelinek-Mercer lambda must be in (0, 1)')
        self.index, self.model, self.parameter = index, model, parameter
        frequencies = np.asarray(index.counts.sum(axis=0)).ravel()
        self.probabilities = frequencies / frequencies.sum()

    def prepare(self, query, doc_ids):
        terms = self.index.vectorizer.transform([query]).indices
        rows = [self.index.doc_rows[doc] for doc in doc_ids]
        return self.index.counts[rows][:, terms].toarray(), self.index.lengths[rows], self.probabilities[terms]

    def score_prepared(self, parts):
        frequencies, lengths, collection = parts
        if self.model == 'dirichlet':
            return np.log1p(frequencies / (self.parameter * collection)).sum(axis=1) - len(collection) * np.log1p(lengths / self.parameter)
        density = np.divide(frequencies, lengths[:, None], out=np.zeros_like(frequencies), where=lengths[:, None] > 0)
        return np.log1p((1 - self.parameter) / self.parameter * density / collection).sum(axis=1)

    def score(self, query, doc_ids):
        return self.score_prepared(self.prepare(query, doc_ids))


