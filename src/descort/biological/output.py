"""Keep analysis outputs compact while retaining temporary plotting checks."""
from contextvars import ContextVar
from functools import wraps
from pathlib import Path
import csv
import json
import logging
import os
import re
import tempfile

_ACTIVE = ContextVar('biological_output_session', default=None)
_FALLBACK_QA = None


def qa_directory():
    """Return scratch storage, never a directory inside the analysis output."""
    session = _ACTIVE.get()
    if session is not None:
        return Path(session.temporary.name)
    # Direct library calls also avoid persistent QA artifacts; TemporaryDirectory
    # removes this scratch directory when the object/process is finalized.
    global _FALLBACK_QA
    if _FALLBACK_QA is None:
        _FALLBACK_QA = tempfile.TemporaryDirectory(prefix='descort_biological_checks_')
    return Path(_FALLBACK_QA.name)


def set_output_root(root):
    session = _ACTIVE.get()
    if session is not None:
        root = Path(root).resolve()
        if session.root != root:
            session.root = root
            session.before = {
                path: session.signature(path) for path in root.rglob('*')
                if path.is_file() and path.suffix in {'.csv', '.tsv', '.txt', '.md'}
            }


def figure_stem(stem):
    """Assign one number per exported figure, shared by all its formats."""
    stem = Path(stem)
    session = _ACTIVE.get()
    if session is None:
        return stem
    key = stem.resolve()
    if key not in session.figures:
        description = re.sub(r'^(?:figure(?:\d+[a-z]?)?_?|\d+_)', '', stem.name)
        number = len(session.figures) + 1
        session.figures[key] = (number, key.with_name(f'figure{number}_{description}'))
    return session.figures[key][1]


def compact_json(path, value, *, required=False):
    """Retain dependency-bearing JSON; log optional snapshots instead of saving."""
    path = Path(path)
    session = _ACTIVE.get()
    if session is None or required:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=2, default=str) + '\n')
        return
    logging.getLogger('biological.outputs').info('%s: %s', path.stem, value)
    # Keep runnable settings in a small readable table, without another JSON.
    if 'parameters' in path.stem:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.with_suffix('.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['parameter', 'value'])
            for name, item in value.items():
                writer.writerow([name, json.dumps(item, default=str) if isinstance(item, (dict, list, tuple)) else item])


class _OutputSession:
    def __init__(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='descort_biological_checks_')
        self.root = None
        self.figures = {}
        self.before = {}

    @staticmethod
    def signature(path):
        stat = path.stat()
        return stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size

    def changed(self, path):
        return self.before.get(path) != self.signature(path)

    def finish(self):
        # Plotting functions sometimes export label/data CSVs before or after
        # saving the image. Rename only sidecars written by this invocation.
        for old, (_, new) in self.figures.items():
            if old == new:
                continue
            for path in old.parent.glob(old.name + '*'):
                suffix = path.name[len(old.name):]
                if (suffix.startswith(('.', '_')) and path.suffix in {'.csv', '.tsv', '.txt'}
                        and self.changed(path)):
                    path.replace(new.with_name(new.name + suffix))
        if self.root is None or not self.figures:
            return
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / 'figure_index.csv').open('w', newline='') as handle:
            writer = csv.writer(handle)
            writer.writerow(['figure_number', 'figure_stem', 'previous_stem'])
            for old, (number, new) in self.figures.items():
                def display(path):
                    try:
                        return str(path.relative_to(self.root))
                    except ValueError:
                        return str(path)
                writer.writerow([number, display(new), display(old)])
        # Update only reports generated in the same invocation; existing reports
        # and scientific result tables are not rewritten.
        renamed = [(old, new) for old, (_, new) in self.figures.items() if old != new]
        if renamed:
            for path in self.root.rglob('*.md'):
                if self.changed(path):
                    # Equal descriptive stems can occur in model/original
                    # subdirectories. Resolve report links by their full path.
                    names = {}
                    counts = {}
                    for old, new in renamed:
                        names[os.path.relpath(old, path.parent)] = os.path.relpath(new, path.parent)
                        names[str(old)] = str(new)
                        counts[old.name] = counts.get(old.name, 0) + 1
                    for old, new in renamed:
                        if counts[old.name] == 1:
                            names.setdefault(old.name, new.name)
                    # A descriptive stem can also occur inside its already
                    # numbered name (e.g. figure1_top_k...). Do not number it twice.
                    pattern = re.compile(r'(?<![\w.-])(?:' + '|'.join(
                        re.escape(name) for name in sorted(names, key=len, reverse=True)) + ')')
                    text = path.read_text()
                    path.write_text(pattern.sub(lambda match: names[match.group()], text))


def clean_analysis_outputs(function):
    """Scope numbering and automatically remove all temporary QA artifacts."""
    @wraps(function)
    def wrapped(*args, **kwargs):
        if _ACTIVE.get() is not None:
            return function(*args, **kwargs)
        session = _OutputSession()
        token = _ACTIVE.set(session)
        try:
            result = function(*args, **kwargs)
            session.finish()
            return result
        finally:
            _ACTIVE.reset(token)
            session.temporary.cleanup()
    return wrapped
