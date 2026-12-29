"""Check the released file inventory and excluded file categories."""
from __future__ import annotations
import json
import hashlib
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    manifest = json.loads((ROOT/'docs/release-manifest.json').read_text(encoding='utf-8'))
    failures = []
    for relative in manifest['sha256']:
        path = ROOT/relative
        if not path.is_file() or not path.resolve().is_relative_to(ROOT):
            failures.append('missing or unsafe: '+relative)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != manifest["sha256"][relative]:
            failures.append("Digest mismatch: " + relative)
    if not (ROOT / ".git").exists():
        print(json.dumps({"files_checked": len(manifest["sha256"]), "failures": failures}))
        return int(bool(failures))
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
        'scope':'Required files and exclusion rules'},indent=2))
    return 1 if failures else 0


if __name__ == '__main__':
    raise SystemExit(main())
