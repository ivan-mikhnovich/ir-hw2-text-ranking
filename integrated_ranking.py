"""Corpus-only correction scoring and frozen exact/stem inference."""

import json
from pathlib import Path

import numpy as np

from morphology import StemAnalyzer, normalized_bm25f_scores
from solution import BM25FRanker, FieldIndex, bm25f_scores, iter_field_docs
from spelling import CorpusSpeller
from spelling_language import BigramLanguageModel
from text_processing import WordAnalyzer


PARAMETERS = ('k1', 'b_title', 'b_body', 'title_weight')


class IntegratedRanker:
    """Apply a frozen correction policy before scoring with own BM25F."""

    def __init__(self, index, config, query_texts=(), documents=()):
        self.index = index
        self.config = dict(config)
        self.ranker = BM25FRanker(index, *(config[name] for name in PARAMETERS))
        self.analyzer = index.vectorizer.build_analyzer()
        self.speller = None
        self.language_model = None
        if config['spelling'] != 'none':
            self.speller = CorpusSpeller(index.vectorizer.vocabulary_, index.df)
        if config['spelling'] == 'context':
            self.language_model = BigramLanguageModel(
                index, self.speller,
                (' '.join(self.analyzer(query)) for query in query_texts),
                documents, 10, 5,
            )

    def score_with_scale(self, query, doc_ids):
        """Return scores and their query-specific BM25F upper bound."""
        config = self.config
        parameters = tuple(config[name] for name in PARAMETERS)
        canonical = ' '.join(self.analyzer(query))
        corrected = canonical
        weight = config['weight']
        if config['spelling'] == 'context' and weight:
            corrected = self.language_model.correct(
                canonical, self.speller, 10, 5, config['penalty'],
            )
        elif config['spelling'] == 'frequency' and weight:
            corrected = self.speller.correct(canonical, 10, 5)
        if corrected == canonical or not weight:
            parts = self.ranker.prepare(query, doc_ids)
            return bm25f_scores(*parts, *parameters), (config['k1'] + 1) * float(parts[2].sum())
        parts = self.ranker.prepare(corrected, doc_ids)
        values = bm25f_scores(*parts, *parameters)
        bound = (config['k1'] + 1) * float(parts[2].sum())
        if weight == 1:
            return values, bound
        original = self.ranker.prepare(query, doc_ids)
        original_values = bm25f_scores(*original, *parameters)
        original_bound = (config['k1'] + 1) * float(original[2].sum())
        return (1 - weight) * original_values + weight * values, (1 - weight) * original_bound + weight * bound

    def score(self, query, doc_ids):
        return self.score_with_scale(query, doc_ids)[0]


def load_ranker(data_dir, config, query_texts=()):
    """Build a single configured correction channel from corpus files."""
    data_dir = Path(data_dir)
    index = FieldIndex(
        iter_field_docs(data_dir / 'vkmarco-docs.tsv'),
        analyzer=WordAnalyzer(config['analyzer']),
    )
    return IntegratedRanker(
        index, config, query_texts,
        iter_field_docs(data_dir / 'vkmarco-docs.tsv'),
    )


class FinalRanker:
    """Linearly combine exact and stem channels with frozen query normalization."""

    def __init__(self, exact, stem, stem_weight):
        if not np.isfinite(stem_weight) or not 0 <= stem_weight <= 1:
            raise ValueError('stem_weight must be finite and between zero and one')
        self.exact = exact
        self.stem = stem
        self.stem_weight = stem_weight

    def score(self, query, doc_ids):
        scores = np.zeros(len(doc_ids), dtype=np.float64)
        if self.stem_weight < 1:
            exact, scale = self.exact.score_with_scale(query, doc_ids)
            scores += (1 - self.stem_weight) * (exact / scale if scale > 0 else exact)
        if self.stem_weight > 0:
            parameters = tuple(getattr(self.stem, name) for name in PARAMETERS)
            scores += self.stem_weight * normalized_bm25f_scores(
                self.stem.prepare(query, doc_ids), parameters,
            )
        return scores


def load_final_ranker(data_dir, query_texts=()):
    """Load published coefficients without reading training labels or caches."""
    config_path = Path(__file__).with_name('ranking_config.json')
    config = json.loads(config_path.read_text(encoding='ascii'))
    weight = config['stem_weight']
    exact = load_ranker(data_dir, config['exact'], query_texts) if weight < 1 else None
    stem = None
    if weight > 0:
        index = FieldIndex(
            iter_field_docs(Path(data_dir) / 'vkmarco-docs.tsv'),
            analyzer=StemAnalyzer(),
        )
        stem = BM25FRanker(index, *(config['stem'][name] for name in PARAMETERS))
    return FinalRanker(exact, stem, weight)
