"""Check native layout recovery in a separate directory."""
import csv
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class NativeLayout(unittest.TestCase):
    def test_recovery(self):
        with tempfile.TemporaryDirectory() as temp:
            target = Path(temp) / 'native'
            command = [sys.executable, '-B', 'run.py', 'prepare', '--out', str(target)]
            subprocess.run(command, cwd=ROOT, check=True)
            with (ROOT / 'configs/paths.csv').open(encoding='utf8', newline='') as stream:
                expected = {r['original']: r['sha256'] for r in csv.DictReader(stream)}
            actual = {p.relative_to(target).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                      for p in target.rglob('*') if p.is_file()}
            self.assertEqual(expected, actual)
            refused = subprocess.run(command, cwd=ROOT, capture_output=True)
            self.assertNotEqual(refused.returncode, 0)

