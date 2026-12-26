"""The repository must stay easy to anonymize for a double-blind supplement: no e-mail addresses, URLs or home paths in any
file, and the authors' names only in the three files that state authorship and license."""
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WITH_NAMES = {'LICENSE', 'README.md', 'pyproject.toml'}
PATTERNS = {
    'e-mail address': re.compile(r'[A-Za-z0-9._%+-]+' + '@' + r'[A-Za-z0-9-]+\.[A-Za-z]{2,}'),
    'URL': re.compile('https?' + '://'),
    'home path': re.compile('/' + 'home/|' + r'[A-Za-z]:[\\/]' + 'Users'),
}


def readable(path):
    """The text of a file. The compressed parts of PNG and PDF files are left out, because random bytes can match a pattern."""
    data = path.read_bytes()
    if path.suffix == '.png':
        i, kept = 8, b''
        while i < len(data):
            n = struct.unpack('>I', data[i:i + 4])[0]
            if data[i + 4:i + 8] != b'IDAT':
                kept += data[i + 4:i + 8 + n]
            i += 12 + n
        data = kept
    elif path.suffix == '.pdf':
        data = re.sub(rb'\bstream\r?\n.*?endstream', b'', data, flags=re.S)
    return data.decode('utf-8', errors='replace')


def test_no_identifying_strings():
    holder = next(line for line in (ROOT / 'LICENSE').read_text(encoding='utf-8').splitlines() if line.startswith('Copyright'))
    names = holder.split('2026 ', 1)[1].split(', ')
    assert len(names) == 4
    patterns = {**PATTERNS, 'author name': re.compile('|'.join(rf'\b({n}|{n.split()[0]})\b' for n in names))}
    hits = []
    for path in sorted(ROOT.rglob('*')):
        if (not path.is_file() or path.suffix == '.pyc'
                or {'.git', '__pycache__', '.pytest_cache'} & set(path.relative_to(ROOT).parts)):
            continue
        text = readable(path)
        name = path.relative_to(ROOT).as_posix()
        for label, pattern in patterns.items():
            if label == 'author name' and name in WITH_NAMES:
                continue
            for m in pattern.finditer(text):
                hits.append(f'{name}: {label}: {m.group(0)}')
    assert not hits, hits
