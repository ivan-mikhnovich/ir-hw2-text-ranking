"""Corpus-only interpolated bigram probabilities for query correction."""

from collections import Counter
import math

import numpy as np

from spelling import TOKEN


class BigramLanguageModel:
    """Count requested query bigrams, never a dense corpus-wide bigram table."""

    def __init__(self, index, speller, queries, documents, max_source_df=10, ratio=5):
        self.vocabulary = index.vectorizer.vocabulary_
        self.counts = np.asarray(index.counts.sum(axis=0)).ravel()
        self.total = float(self.counts.sum() + len(self.vocabulary) + 1)
        pairs = set()
        for query in queries:
            words = TOKEN.findall(query.lower())
            choices = [self.options(word, speller, max_source_df, ratio) for word in words]
            for left, right in zip(choices, choices[1:]):
                pairs.update((a, b) for a in left for b in right)
        wanted_left = {left for left, _ in pairs}
        self.bigrams = Counter()
        self.prefixes = Counter()
        analyzer = index.vectorizer.build_analyzer()
        for _, title, body in documents:
            for field in (title, body):
                words = analyzer(field)
                for left, right in zip(words, words[1:]):
                    if left in wanted_left:
                        self.prefixes[left] += 1
                        if (left, right) in pairs:
                            self.bigrams[left, right] += 1

    @staticmethod
    def options(word, speller, max_source_df, ratio):
        """Retain the original word alongside eligible one-edit alternatives."""
        count = speller.frequency(word)
        if count > max_source_df:
            return [word]
        return [word] + [
            candidate for candidate, df in speller.candidates(word)
            if df >= ratio * max(1, count)
        ]

    def unigram(self, word):
        """Use add-one smoothing, including an unknown-word category."""
        column = self.vocabulary.get(word)
        count = float(self.counts[column]) if column is not None else 0
        return (count + 1) / self.total

    def conditional(self, left, right):
        """Mix bigram MLE and smoothed unigram equally; back off unseen prefixes."""
        count = self.prefixes[left]
        unigram = self.unigram(right)
        if not count:
            return unigram
        return 0.5 * self.bigrams[left, right] / count + 0.5 * unigram

    def correct(self, query, speller, max_source_df, ratio, error_penalty):
        """Greedily improve sequence log probability minus a cost per edit."""
        matches = list(TOKEN.finditer(query))
        words = [match.group().lower() for match in matches]
        replacements = {}
        for i, original in enumerate(words):
            def local_score(word):
                probability = self.conditional(words[i - 1], word) if i else self.unigram(word)
                score = math.log(probability)
                if i + 1 < len(words):
                    score += math.log(self.conditional(word, words[i + 1]))
                return score - (error_penalty if word != original else 0)

            best = original
            score = local_score(original)
            for candidate in self.options(original, speller, max_source_df, ratio)[1:]:
                candidate_score = local_score(candidate)
                if candidate_score > score:
                    best, score = candidate, candidate_score
            if best != original:
                words[i] = best
                replacements[matches[i].start()] = best
        return TOKEN.sub(lambda match: replacements.get(match.start(), match.group()), query)
