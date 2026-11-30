"""Check the released file inventory and excluded file categories."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    manifest = json.loads((ROOT/'docs/release-manifest.json').read_text(encoding='utf-8'))
    failures = []
    for relative, expected in manifest['sha256'].items():
        path = ROOT/relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            failures.append('missing or changed: '+relative)
    private = subprocess.run(['git','check-ignore','private_materials/proposals/example.docx'],
                             cwd=ROOT, capture_output=True, text=True)
    if private.returncode != 0:
        failures.append('proposal exclusion is not active')
    tracked = subprocess.check_output(['git','ls-files','-z'],cwd=ROOT).decode().split('\0')
    forbidden = ('private_materials/', 'data/raw/', 'data/processed/', 'paper/',
                 'manuscript/', 'submission/', 'docs/audits/', 'doc/internal/')
    for name in tracked:
        if name.startswith(forbidden) or name == 'AGENTS.md' or Path(name).name.startswith('~$') or name.endswith(('.pem','.key','.pt','.pth','.ckpt','.docx','.doc','.tex','.bib','.bbl')):
            failures.append('forbidden tracked asset: '+name)
    print(json.dumps({'files_checked':len(manifest['sha256']), 'failures':failures,
        'scope':'Released file integrity and exclusion rules'},indent=2))
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
