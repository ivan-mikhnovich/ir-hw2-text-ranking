"""Explicit word tokenization shared by documents and queries."""

import re
import unicodedata


class WordAnalyzer:
    """Preserve short words and numbers, optionally normalizing accents and yo."""

    def __init__(self, mode='all'):
        if mode not in ('baseline', 'all', 'normalized'):
            raise ValueError('Unknown word analysis mode')
        self.mode = mode
        self.pattern = re.compile(r'(?u)\b\w\w+\b' if mode == 'baseline' else r'(?u)\b\w+\b')

    def __call__(self, text):
        text = text.lower()
        if self.mode == 'normalized':
            text = unicodedata.normalize('NFC', text)
            text = text.replace('\u0301', '').replace('\u0300', '')
            text = text.replace('\u0451', '\u0435')
        return self.pattern.findall(text)
