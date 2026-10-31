"""Conservative one-edit query correction using only corpus document counts."""

from functools import lru_cache
import math
import re
import string


RUSSIAN = ''.join(chr(code) for code in range(0x430, 0x450)) + '\u0451'
TOKEN = re.compile(r'(?u)\b\w\w+\b')


class CorpusSpeller:
    """Generate one-edit candidates and prefer sufficiently frequent words."""

    def __init__(self, vocabulary, document_frequencies):
        self.vocabulary = vocabulary
        self.df = document_frequencies

    def frequency(self, word):
        """Return corpus document frequency, or zero outside the index."""
        column = self.vocabulary.get(word)
        return int(self.df[column]) if column is not None else 0

    @lru_cache(maxsize=20000)
    def candidates(self, word):
        """Find corpus words one insertion, deletion, substitution or swap away."""
        if not 4 <= len(word) <= 30:
            return ()
        if all(letter in RUSSIAN for letter in word):
            alphabet = RUSSIAN
        elif all(letter in string.ascii_lowercase for letter in word):
            alphabet = string.ascii_lowercase
        else:
            return ()
        splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
        edits = {left + right[1:] for left, right in splits if right}
        edits.update(
            left + right[1] + right[0] + right[2:]
            for left, right in splits if len(right) > 1
        )
        edits.update(
            left + letter + right[1:]
            for left, right in splits if right for letter in alphabet
        )
        edits.update(
            left + letter + right
            for left, right in splits for letter in alphabet
        )
        edits.discard(word)
        known = [(candidate, self.frequency(candidate)) for candidate in edits]
        return tuple(sorted(
            ((candidate, count) for candidate, count in known if count >= 3),
            key=lambda item: (-item[1], item[0]),
        ))

    def correct(self, query, max_source_df=2, frequency_ratio=20):
        """Preserve common words and require a corpus-frequency advantage."""
        def replace(match):
            original = match.group()
            word = original.lower()
            count = self.frequency(word)
            if count > max_source_df:
                return original
            candidates = self.candidates(word)
            if candidates and candidates[0][1] >= frequency_ratio * max(1, count):
                return candidates[0][0]
            return original

        return TOKEN.sub(replace, query)


class SpellingRanker:
    """Mix original and corrected query scores without changing documents."""

    def __init__(
        self, ranker, max_source_df=2, frequency_ratio=20, weight=1,
        language_model=None, error_penalty=4,
    ):
        if max_source_df < 0:
            raise ValueError('max_source_df must be nonnegative')
        if not math.isfinite(frequency_ratio) or frequency_ratio <= 1:
            raise ValueError('frequency_ratio must be finite and greater than one')
        if not math.isfinite(weight) or not 0 <= weight <= 1:
            raise ValueError('weight must be finite and between zero and one')
        if not math.isfinite(error_penalty) or error_penalty < 0:
            raise ValueError('error_penalty must be finite and nonnegative')
        self.ranker = ranker
        self.speller = CorpusSpeller(ranker.index.vectorizer.vocabulary_, ranker.index.df)
        self.max_source_df = max_source_df
        self.frequency_ratio = frequency_ratio
        self.weight = weight
        self.language_model = language_model
        self.error_penalty = error_penalty

    def score(self, query, doc_ids):
        """Keep the original score exactly when correction is disabled or absent."""
        if self.weight == 0:
            return self.ranker.score(query, doc_ids)
        if self.language_model is None:
            corrected = self.speller.correct(
                query, self.max_source_df, self.frequency_ratio,
            )
        else:
            corrected = self.language_model.correct(
                query, self.speller, self.max_source_df,
                self.frequency_ratio, self.error_penalty,
            )
        if corrected == query:
            return self.ranker.score(query, doc_ids)
        corrected_scores = self.ranker.score(corrected, doc_ids)
        if self.weight == 1:
            return corrected_scores
        return (1 - self.weight) * self.ranker.score(query, doc_ids) + self.weight * corrected_scores
