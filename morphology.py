"""Normalized Russian-only Snowball analysis and comparable BM25F channels."""

from functools import lru_cache
import re

import numpy as np
import snowballstemmer

from solution import bm25f_scores
from text_processing import WordAnalyzer


class StemAnalyzer:
    """Stem Russian-only tokens; preserve normalized ASCII and mixed tokens.

    The bounded cache belongs to this analyzer, not to a global corpus cache.
    Normalization is identical to WordAnalyzer('normalized') for both fields
    and queries. Snowball suffix conflation is not dictionary lemmatization.
    """

    def __init__(self, cache_size=100_000):
        if cache_size < 0:
            raise ValueError('cache_size must be nonnegative')
        self.words = WordAnalyzer('normalized')
        self.russian = re.compile(r'[\u0430-\u044f]+\Z')
        stemmer = snowballstemmer.stemmer('russian')
        self.stem = lru_cache(maxsize=cache_size)(stemmer.stemWord)

    def __call__(self, text):
        return [
            self.stem(token) if self.russian.fullmatch(token) else token
            for token in self.words(text)
        ]


def normalized_bm25f_scores(prepared, parameters):
    """Divide a channel by its query-specific BM25F upper bound.

    Distinct in-vocabulary query terms are used, exactly as in BM25FRanker.
    An entirely OOV query stays zero. The positive denominator cannot change
    rankings within a channel, but makes the two channels' blend comparable.
    """
    denominator = (parameters[0] + 1) * float(np.sum(prepared[2]))
    scores = bm25f_scores(*prepared, *parameters)
    return scores / denominator if denominator > 0 else scores


class MorphologyRanker:
    """Blend independently configured exact and stemmed BM25F rankers."""

    def __init__(self, exact_ranker, stem_ranker, stem_weight):
        if not np.isfinite(stem_weight) or not 0 <= stem_weight <= 1:
            raise ValueError('stem_weight must be finite and between zero and one')
        self.exact_ranker = exact_ranker
        self.stem_ranker = stem_ranker
        self.stem_weight = stem_weight

    def score(self, query, doc_ids):
        scores = np.zeros(len(doc_ids), dtype=np.float64)
        for ranker, weight in (
            (self.exact_ranker, 1 - self.stem_weight),
            (self.stem_ranker, self.stem_weight),
        ):
            if weight:
                parameters = (
                    ranker.k1, ranker.b_title, ranker.b_body, ranker.title_weight,
                )
                scores += weight * normalized_bm25f_scores(
                    ranker.prepare(query, doc_ids), parameters,
                )
        return scores
