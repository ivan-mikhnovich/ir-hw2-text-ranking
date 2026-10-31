"""Baseline tokenization and optional Russian morphology, with bounded caching.

Stopword removal is a POS-based heuristic, not a classic stopword list: only
PREP, CONJ, PRCL, and INTJ in the highest-ranked original-token parse are removed.
Pronouns, adverbs, and other content classes are retained. Optional Unicode
normalization precedes tokenization and parsing; POS is determined before lemma
replacement, and lemma output receives the same optional normalization.
"""

from functools import lru_cache
import hashlib
from importlib.metadata import version
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unicodedata


_TOKEN_PATTERN = re.compile(r'(?u)\b\w\w+\b')
_RUSSIAN_WORD = re.compile(r'[\u0430-\u044f\u0451]+\Z')
_FUNCTION_POS = frozenset(('PREP', 'CONJ', 'PRCL', 'INTJ'))
MORPHOLOGY_CACHE_SIZE = 300_000
_PREPROCESSING_CACHE_VERSION = 1
_HASH_CHUNK_SIZE = 1024 * 1024


def normalize_text(text):
    """Remove combining accents and fold yo, without decomposing short i.

    Compose first so a decomposed short i (i plus breve) remains short i rather
    than becoming plain i when combining marks are removed.
    """
    text = unicodedata.normalize('NFC', text)
    return ''.join(char for char in text if char not in ('\u0301', '\u0300')).replace(
        '\u0451', '\u0435',
    ).replace('\u0401', '\u0415')


@lru_cache(maxsize=1)
def _morphology():
    """Import dictionaries only when a morphology-enabled analyzer needs them."""
    import pymorphy3

    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=MORPHOLOGY_CACHE_SIZE)
def _russian_annotation(word):
    """Cache only a normal-form string and a function-class flag, not parses."""
    parsed = _morphology().parse(word)[0]
    return parsed.normal_form, parsed.tag.POS in _FUNCTION_POS


class TextAnalyzer:
    """Callable CountVectorizer analyzer using a shared bounded word-type cache.

    All options off reproduces lowercase ``(?u)\\b\\w\\w+\\b`` tokenization.
    Latin, mixed-script, underscored, and numeric tokens never enter morphology.
    With stopword removal alone, retained tokens keep their original inflection
    (subject only to lowercase and the explicitly requested normalization).
    """

    def __init__(self, lemmatize=False, remove_stopwords=False, normalize=False):
        self.lemmatize = lemmatize
        self.remove_stopwords = remove_stopwords
        self.normalize = normalize

    def tokenize(self, text):
        """Tokenize before optional morphology, applying only requested folding."""
        if self.normalize:
            text = normalize_text(text)
        return _TOKEN_PATTERN.findall(text.lower())

    def __call__(self, text):
        tokens = self.tokenize(text)
        if not (self.lemmatize or self.remove_stopwords):
            return tokens
        result = []
        for token in tokens:
            if not _RUSSIAN_WORD.fullmatch(token):
                result.append(token)
                continue
            lemma, is_function = _russian_annotation(token)
            if self.remove_stopwords and is_function:
                continue
            if self.lemmatize:
                token = normalize_text(lemma) if self.normalize else lemma
            result.append(token)
        return result


def iter_preprocessed_fields(path, analyzer):
    """Stream TSV document titles and bodies through the same query analyzer."""
    with Path(path).open(encoding='utf-8') as source:
        for line in source:
            fields = line.rstrip('\n').split('\t', 3)
            fields += [''] * (4 - len(fields))
            doc_id, _, title, body = fields
            yield doc_id, ' '.join(analyzer(title)), ' '.join(analyzer(body))


def _sha256_stream(source):
    digest = hashlib.sha256()
    for chunk in iter(lambda: source.read(_HASH_CHUNK_SIZE), b''):
        digest.update(chunk)
    return digest.hexdigest()


def _sha256_file(path):
    with Path(path).open('rb') as source:
        return _sha256_stream(source)


def _cache_fingerprint(path, analyzer):
    flags = {
        'lemmatize': bool(analyzer.lemmatize),
        'remove_stopwords': bool(analyzer.remove_stopwords),
        'normalize': bool(analyzer.normalize),
    }
    dependencies = {}
    if flags['lemmatize'] or flags['remove_stopwords']:
        dependencies = {
            'pymorphy3': version('pymorphy3'),
            'pymorphy3-dicts-ru': version('pymorphy3-dicts-ru'),
        }
    fingerprint = {
        'source_sha256': _sha256_file(path),
        'flags': flags,
        'cache_version': _PREPROCESSING_CACHE_VERSION,
        'implementation_sha256': _sha256_file(__file__),
        'python_version': list(sys.version_info[:3]),
        'unicode_version': unicodedata.unidata_version,
        'dependencies': dependencies,
    }
    encoded = json.dumps(fingerprint, sort_keys=True).encode('ascii')
    key = hashlib.sha256(encoded).hexdigest()
    # One replaceable slot per source and flag combination bounds disk growth
    # across source edits, code updates, and dictionary upgrades.
    slot_data = {'source': str(path.resolve()), 'flags': flags}
    slot = hashlib.sha256(
        json.dumps(slot_data, sort_keys=True).encode('utf-8'),
    ).hexdigest()
    return slot, key, fingerprint


def _open_cached_payload(payload_path, metadata_path, key):
    payload = None
    try:
        with metadata_path.open(encoding='utf-8') as source:
            metadata = json.load(source)
        if not isinstance(metadata, dict) or metadata.get('key') != key:
            return None
        payload = payload_path.open('rb')
        if _sha256_stream(payload) != metadata.get('payload_sha256'):
            payload.close()
            return None
        payload.seek(0)
        return payload
    except (OSError, ValueError):
        if payload is not None:
            payload.close()
        return None


def _build_cached_payload(path, analyzer, payload_path, metadata_path, key, fingerprint):
    payload = tempfile.NamedTemporaryFile(
        mode='w+b', prefix='.preprocessing-', suffix='.tmp',
        dir=payload_path.parent, delete=False,
    )
    metadata_temp = None
    try:
        source_digest = hashlib.sha256()
        payload_digest = hashlib.sha256()
        with path.open('rb') as source:
            for document_count, raw_line in enumerate(source, 1):
                source_digest.update(raw_line)
                fields = raw_line.decode('utf-8').rstrip('\r\n').split('\t', 3)
                fields += [''] * (4 - len(fields))
                doc_id, url, title, body = fields
                title = ' '.join(analyzer(title))
                body = ' '.join(analyzer(body))
                row = f'{doc_id}\t{url}\t{title}\t{body}\n'.encode('utf-8')
                payload.write(row)
                payload_digest.update(row)
                if document_count % 1000 == 0:
                    print(
                        f'Preprocessing cache build: processed {document_count} documents',
                        file=sys.stderr,
                    )
        if source_digest.hexdigest() != fingerprint['source_sha256']:
            raise RuntimeError('Document source changed while building preprocessing cache')
        payload.flush()
        os.fsync(payload.fileno())
        metadata = {
            'key': key,
            'fingerprint': fingerprint,
            'payload_sha256': payload_digest.hexdigest(),
        }
        with tempfile.NamedTemporaryFile(
            mode='w', encoding='utf-8', prefix='.preprocessing-', suffix='.tmp',
            dir=payload_path.parent, delete=False,
        ) as target:
            metadata_temp = Path(target.name)
            json.dump(metadata, target, sort_keys=True)
            target.write('\n')
            target.flush()
            os.fsync(target.fileno())
        # Metadata is committed last. A reader checks the payload hash on its
        # own open handle, so interruption or concurrent replacement cannot
        # expose an incomplete or mismatched payload as a valid cache hit.
        os.replace(payload.name, payload_path)
        os.replace(metadata_temp, metadata_path)
        payload.seek(0)
        return payload
    except BaseException:
        payload.close()
        raise
    finally:
        Path(payload.name).unlink(missing_ok=True)
        if metadata_temp is not None:
            metadata_temp.unlink(missing_ok=True)


def cached_preprocessed_fields(path, analyzer, cache_dir=None):
    """Stream normalized documents from a reusable, content-validated TSV cache.

    Cache entries retain the original four-column document schema and URL.
    Every lookup streams a source SHA256 and verifies the complete cached
    payload, but a warm lookup never invokes the analyzer or morphology.
    The default directory is ``Path(path).parent / 'cache'``. Each source has
    at most eight replaceable entries, one for each analyzer flag combination;
    neither corpus data nor a corpus-sized token cache is held in memory.
    """
    path = Path(path)
    cache_dir = path.parent / 'cache' if cache_dir is None else Path(cache_dir)
    slot, key, fingerprint = _cache_fingerprint(path, analyzer)
    cache_dir.mkdir(parents=True, exist_ok=True)
    payload_path = cache_dir / f'preprocessed-{slot}.tsv'
    metadata_path = cache_dir / f'preprocessed-{slot}.json'
    payload = _open_cached_payload(payload_path, metadata_path, key)
    if payload is None:
        payload = _build_cached_payload(
            path, analyzer, payload_path, metadata_path, key, fingerprint,
        )
        print(f'Preprocessing cache build complete: {payload_path}', file=sys.stderr)
    else:
        print(f'Preprocessing cache hit: {payload_path}', file=sys.stderr)
    with io.TextIOWrapper(payload, encoding='utf-8') as source:
        for line in source:
            fields = line.rstrip('\n').split('\t', 3)
            doc_id, _, title, body = fields
            yield doc_id, title, body


class PreprocessedRanker:
    """Normalize each query once, forwarding scores and candidate order intact."""

    def __init__(self, base_ranker, analyzer):
        self.base_ranker = base_ranker
        self.analyzer = analyzer

    def score(self, query, doc_ids):
        return self.base_ranker.score(' '.join(self.analyzer(query)), doc_ids)
