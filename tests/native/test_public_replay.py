"""Exercise file checks in a disposable miniature checkout."""
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("replay_inputs", ROOT / "replay_inputs.py")
checks = importlib.util.module_from_spec(spec)
spec.loader.exec_module(checks)


class InventoryTest(unittest.TestCase):
    def test_scope(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checks.ROOT = root
            self.addCleanup(setattr, checks, "ROOT", ROOT)
            (root / "configs").mkdir()
            (root / "configs/replay.json").write_text(json.dumps({"statistics": ["input.csv"]}))
            for name in ("README.md", "run.py", "replay_inputs.py", "input.csv"):
                (root / name).write_bytes(b"example")
            with (root / "MANIFEST.csv").open("w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["path", "bytes", "sha256"])
                for path in root.rglob("*"):
                    if path.is_file() and path.name != "MANIFEST.csv":
                        data = path.read_bytes()
                        writer.writerow([path.relative_to(root).as_posix(), len(data),
                                         hashlib.sha256(data).hexdigest()])
            checks.check("verify")
            (root / "README.md").write_bytes(b"changed")
            checks.check("statistics")
            with self.assertRaisesRegex(ValueError, "README"):
                checks.check("verify")
            (root / "input.csv").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "input.csv"):
                checks.check("statistics")
