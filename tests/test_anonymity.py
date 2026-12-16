"""The repository must stay anonymizable: no e-mail addresses, URLs or absolute home paths in any file."""
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PATTERNS = {
    'e-mail address': re.compile(r'[A-Za-z0-9._%+-]+' + '@' + r'[A-Za-z0-9-]+\.[A-Za-z]{2,}'),
    'URL': re.compile('https?' + '://'),
    'home path': re.compile('/' + 'home/|' + r'[A-Za-z]:[\\/]' + 'Users'),
}


def test_no_identifying_strings():
    hits = []
    for path in sorted(ROOT.rglob('*')):
        if (not path.is_file() or path.suffix == '.pyc'
                or {'.git', '__pycache__', '.pytest_cache'} & set(path.relative_to(ROOT).parts)):
            continue
        text = path.read_text(encoding='utf-8', errors='replace')
        for label, pattern in PATTERNS.items():
            for m in pattern.finditer(text):
                hits.append(f'{path.relative_to(ROOT)}: {label}: {m.group(0)}')
    assert not hits, hits
