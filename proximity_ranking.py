"""Raw-token title coverage, body windows, and exact phrase evidence."""

import numpy as np

from solution import iter_field_docs


FEATURE_NAMES = ('TitleCoverage', 'BodyProximity', 'PhraseBonus')


def shortest_window(tokens, required):
    """Return the shortest inclusive window covering every required token."""
    if not required:
        return 0
    counts = {}
    left = 0
    best = len(tokens) + 1
    for right, token in enumerate(tokens):
        if token in required:
            counts[token] = counts.get(token, 0) + 1
        while len(counts) == len(required):
            best = min(best, right - left + 1)
            outgoing = tokens[left]
            if outgoing in counts:
                counts[outgoing] -= 1
                if counts[outgoing] == 0:
                    del counts[outgoing]
            left += 1
    return best if best <= len(tokens) else 0


def _phrase_prefix(phrase):
    """Prepare the linear-time exact sequence matcher once per query."""
    prefix = [0] * len(phrase)
    matched = 0
    for position in range(1, len(phrase)):
        while matched and phrase[position] != phrase[matched]:
            matched = prefix[matched - 1]
        if phrase[position] == phrase[matched]:
            matched += 1
        prefix[position] = matched
    return prefix


def _contains_phrase(tokens, phrase, prefix):
    if not phrase:
        return False
    matched = 0
    for token in tokens:
        while matched and token != phrase[matched]:
            matched = prefix[matched - 1]
        if token == phrase[matched]:
            matched += 1
            if matched == len(phrase):
                return True
    return False


def build_features(corpus_path, queries_by_doc, index):
    """Stream requested documents once and return IDF-scaled three-feature rows.

    Query requirements include unknown words. Only the common positive BM25
    IDF scale ignores unknown words; neither coverage nor window matching does.
    No document text survives the current iteration.
    """
    analyze = index.vectorizer.build_analyzer()
    vocabulary = index.vectorizer.vocabulary_
    n = index.counts.shape[0]
    idf = np.log1p((n - index.df + 0.5) / (index.df + 0.5))
    prepared = {}
    for queries in queries_by_doc.values():
        for query in queries:
            if query not in prepared:
                phrase = analyze(query)
                required = set(phrase)
                scale = sum(float(idf[vocabulary[token]]) for token in sorted(required)
                            if token in vocabulary)
                prepared[query] = phrase, required, _phrase_prefix(phrase), scale
    features = {}
    for doc_id, title, body in iter_field_docs(corpus_path):
        queries = queries_by_doc.get(doc_id)
        if not queries:
            continue
        title_tokens = analyze(title)
        body_tokens = analyze(body)
        title_terms = set(title_tokens)
        for query in queries:
            phrase, required, prefix, scale = prepared[query]
            values = np.zeros(3, dtype=np.float64)
            if required and scale:
                values[0] = len(required & title_terms) / len(required)
                window = shortest_window(body_tokens, required)
                values[1] = len(required) / window if window else 0.0
                values[2] = (float(_contains_phrase(title_tokens, phrase, prefix))
                             + 0.25 * _contains_phrase(body_tokens, phrase, prefix))
                values *= scale
            features[query, doc_id] = values
    return features


class ProximityRanker:
    """Add cached positional lexical evidence to the supplied real text ranker."""

    def __init__(self, base_ranker, features, weights):
        weights = np.asarray(weights, dtype=np.float64)
        if weights.shape != (3,) or not np.isfinite(weights).all() or (weights < 0).any():
            raise ValueError('weights must contain three finite nonnegative numbers')
        self.base_ranker = base_ranker
        self.features = features
        self.weights = weights

    def score(self, query, doc_ids):
        base = self.base_ranker.score(query, doc_ids)
        if not self.weights.any() or not len(doc_ids):
            return base
        values = np.asarray([self.features[query, doc_id] for doc_id in doc_ids])
        return base + values @ self.weights
