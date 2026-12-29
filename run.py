"""Offline reproduction from the organised checkout or its native file layout."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT / 'configs'


def inside(base, relative):
    path = base / relative
    if (Path(relative).is_absolute() or '..' in Path(relative).parts
            or not path.resolve().is_relative_to(base) or path.is_symlink()):
        raise ValueError(f'Unsafe path {relative}')
    return path


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify(action):
    with (ROOT / 'MANIFEST.csv').open(encoding='utf8', newline='') as stream:
        rows = list(csv.DictReader(stream))
    files = {row['path']: row for row in rows}
    if not rows or len(files) != len(rows):
        raise ValueError('Invalid file inventory')
    with (CONFIG / 'paths.csv').open(encoding='utf8', newline='') as stream:
        mapping = {r['original']: r for r in csv.DictReader(stream)}
    selected = set(files)
    native = set(mapping)
    if action in ('statistics', 'figures'):
        plan = json.loads((CONFIG / 'replay.json').read_text(encoding='utf8'))
        native = set(plan[action]) | {'run.py', 'replay_inputs.py', 'configs/replay.json', 'MANIFEST.csv'}
        selected = {mapping[path]['current'] for path in native}
        selected.update(['run.py', 'configs/paths.csv', 'configs/restore.json'])
    for name in sorted(selected):
        row = files[name]
        path = inside(ROOT, name)
        if not path.is_file() or path.stat().st_size != int(row['bytes']) or digest(path.read_bytes()) != row['sha256']:
            raise ValueError(f'Digest mismatch: {name}')
    print(f'Checked {len(selected)} files for {action}', flush=True)
    return [mapping[key] for key in sorted(native)]


def restore(folder, rows):
    edits = json.loads((CONFIG / 'restore.json').read_text(encoding='utf8'))
    for row in rows:
        key = row['original']
        data = inside(ROOT, row['current']).read_bytes()
        if key in edits:
            lines = data.decode('utf8').splitlines(keepends=True)
            for start, end, previous in reversed(edits[key]):
                lines[start:end] = previous
            data = ''.join(lines).encode('utf8')
        if digest(data) != row['sha256']:
            raise ValueError(f'Native file mismatch: {key}')
        dest = inside(folder, key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open('xb') as stream:
            stream.write(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['verify', 'prepare', 'statistics', 'figures', 'reproduce'])
    parser.add_argument('--out', type=Path, help='New folder outside this checkout or under outputs/')
    args = parser.parse_args()
    rows = verify(args.action)
    out = args.out.resolve() if args.out else None
    if out and (out.exists() or (out.is_relative_to(ROOT) and not out.is_relative_to(ROOT / 'outputs'))):
        parser.error('Choose a new output folder outside the checkout or under outputs/')
    if args.action == 'prepare':
        if out is None:
            out = Path(tempfile.mkdtemp(prefix='native-'))
        else:
            out.mkdir(parents=True, exist_ok=False)
        restore(out, rows)
        print(out)
        return
    with tempfile.TemporaryDirectory(prefix='paper-') as temp:
        restore(Path(temp), rows)
        command = [sys.executable, '-B', 'run.py', args.action]
        if out:
            command.extend(['--out', str(out)])
        subprocess.run(command, cwd=temp, check=True, env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))


if __name__ == '__main__':
    main()

