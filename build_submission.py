#!/usr/bin/env python3
"""Bundle the frozen inference path from its original runtime definitions."""

import ast
import json
from pathlib import Path
import stat
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


ROOT = Path(__file__).resolve().parent
ARCHIVE = ROOT / 'hw2_Mikhnovich.zip'
SOURCES = {
    'solution.py': (
        'read_queries', 'iter_field_docs', '_count_vectorizer', 'TextIndex',
        'FieldIndex', 'bm25f_scores', 'BM25FRanker',
    ),
    'text_processing.py': ('WordAnalyzer',),
    'spelling.py': ('RUSSIAN', 'TOKEN', 'CorpusSpeller'),
    'morphology.py': ('StemAnalyzer', 'normalized_bm25f_scores'),
    'integrated_ranking.py': (
        'PARAMETERS', 'IntegratedRanker', 'load_ranker', 'FinalRanker',
        'load_final_ranker',
    ),
}
IMPORTS = '''import argparse
import csv
from functools import lru_cache
from pathlib import Path
import re
import string
from timeit import default_timer as timer
import unicodedata

import numpy as np
import snowballstemmer
from sklearn.feature_extraction.text import CountVectorizer
'''


def declarations(filename):
    """Read named top-level definitions without executing production imports."""
    tree = ast.parse((ROOT / filename).read_text(encoding='utf-8'))
    result = {}
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            result[node.name] = node
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    result[target.id] = node
    return result


def remove_context_channel(channel):
    """Drop only the unavailable context branch of the frozen frequency model."""
    methods = {node.name: node for node in channel.body if isinstance(node, ast.FunctionDef)}
    initialization = methods['__init__']
    context = [
        node for node in initialization.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "config['spelling'] == 'context'"
    ]
    if len(context) != 1:
        raise ValueError('IntegratedRanker context initialization changed')
    initialization.body.remove(context[0])
    initialization.body = [
        node for node in initialization.body
        if not (isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == 'self.language_model')
    ]
    scoring = methods['score_with_scale']
    context = [
        node for node in scoring.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "config['spelling'] == 'context' and weight"
    ]
    if len(context) != 1 or len(context[0].orelse) != 1:
        raise ValueError('IntegratedRanker context scoring changed')
    position = scoring.body.index(context[0])
    scoring.body[position:position + 1] = context[0].orelse


def submission_main(original):
    """Retain the original CSV loop and final inference; omit experiment flags."""
    body = original.body
    parser = body[0]
    if ast.unparse(parser.targets[0]) != 'parser':
        raise ValueError('Submission parser changed')
    for keyword in parser.value.keywords:
        if keyword.arg == 'description':
            keyword.value = ast.Constant('Frozen exact/stem BM25F ranking')
    options = [
        node for node in body
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == 'parser.add_argument'
        and node.value.args[0].value in ('--submission_file', 'data_dir')
    ]
    assignments = {
        node.targets[0].id: node for node in body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    }
    final = [
        node for node in body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "args.method == 'final'"
    ]
    csv_start = [
        i for i, node in enumerate(body)
        if isinstance(node, ast.With) and any(
            isinstance(child, ast.Constant) and child.value == 'objects.csv'
            for child in ast.walk(node)
        )
    ]
    if len(options) != 2 or len(final) != 1 or len(csv_start) != 1:
        raise ValueError('Submission CLI or CSV output structure changed')
    original.body = [parser, *options, *(assignments[name] for name in ('args', 'start', 'test_queries'))]
    original.body.extend(node for node in final[0].body if not isinstance(node, ast.ImportFrom))
    original.body.extend(body[csv_start[0]:])
    return original


def bundled_solution():
    config = json.loads((ROOT / 'ranking_config.json').read_text(encoding='ascii'))
    if config['exact']['spelling'] != 'frequency':
        raise ValueError('The archive specialization requires frequency spelling')
    nodes = ast.parse(IMPORTS).body
    for filename, names in SOURCES.items():
        source = declarations(filename)
        for name in names:
            node = source[name]
            if name == 'TextIndex':
                node.body = [method for method in node.body if not (
                    isinstance(method, ast.FunctionDef) and method.name == '__init__'
                )]
            elif name == 'IntegratedRanker':
                remove_context_channel(node)
            elif name == 'load_final_ranker':
                if [ast.unparse(statement.targets[0]) for statement in node.body[1:3]] != ['config_path', 'config']:
                    raise ValueError('Frozen configuration loading changed')
                node.body[1:3] = ast.parse('config = ' + repr(config)).body
            nodes.append(node)
    nodes.append(submission_main(declarations('solution.py')['main']))
    nodes.extend(ast.parse("if __name__ == '__main__':\n    main()\n").body)
    module = ast.fix_missing_locations(ast.Module(body=nodes, type_ignores=[]))
    text = '#!/usr/bin/env python3\n' + ast.unparse(module) + '\n'
    return text.encode('ascii', errors='backslashreplace')


def main():
    files = (
        ('solution.py', bundled_solution(), 0o755),
        ('requirements.txt', (ROOT / 'requirements.txt').read_bytes(), 0o644),
        ('README.md', (ROOT / 'README.md').read_bytes(), 0o644),
    )
    with ZipFile(ARCHIVE, 'w', compression=ZIP_DEFLATED, compresslevel=9) as archive:
        for name, content, mode in files:
            info = ZipInfo(name, date_time=(1980, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = (stat.S_IFREG | mode) << 16
            info.compress_type = ZIP_DEFLATED
            archive.writestr(info, content, compresslevel=9)
    print(ARCHIVE.name)


if __name__ == '__main__':
    main()
