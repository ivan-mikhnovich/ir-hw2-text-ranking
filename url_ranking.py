"""Independent lexical URL evidence for a frozen text ranker."""

from pathlib import Path
from urllib.parse import unquote, urlsplit

from solution import BM25Ranker, TextIndex


def url_text(url, view='full'):
    """Decode URL components without letting encoded delimiters change structure."""
    if view not in ('full', 'path'):
        raise ValueError('view must be full or path')
    value = url.strip()
    # A bare host (including host:port) needs an authority marker.
    if not value.startswith('//') and '://' not in value:
        value = '//' + value
    try:
        parsed = urlsplit(value)
        host = parsed.hostname or ''
    except ValueError:
        # Malformed authorities still have useful path text; do not crash indexing.
        parsed = urlsplit(value.replace('[', '%5B').replace(']', '%5D'))
        host = parsed.netloc.rsplit('@', 1)[-1].split(':', 1)[0]
    components = (host, parsed.path, parsed.query) if view == 'full' else (parsed.path,)
    return ' '.join(unquote(part, encoding='utf-8', errors='replace') for part in components)


def iter_url_docs(path):
    """Stream document identifiers and URLs from the four-column corpus."""
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            fields = line.rstrip('\n').split('\t', 3)
            fields += [''] * (4 - len(fields))
            yield fields[0], fields[1]


class URLIndex(TextIndex):
    """Index decoded URL text using the baseline CountVectorizer tokenizer."""

    def __init__(self, documents, view='full'):
        if view not in ('full', 'path'):
            raise ValueError('view must be full or path')
        self.view = view
        super().__init__((doc_id, url_text(url, view)) for doc_id, url in documents)


class URLRanker:
    """Add independently normalized URL BM25 evidence to a base ranker."""

    def __init__(self, base_ranker, url_index, weight):
        self.base_ranker = base_ranker
        self.url_ranker = BM25Ranker(url_index, 0.9, 0.5)
        self.weight = weight

    def score(self, query, doc_ids):
        base = self.base_ranker.score(query, doc_ids)
        if self.weight == 0:
            return base
        return base + self.weight * self.url_ranker.score(query, doc_ids)
