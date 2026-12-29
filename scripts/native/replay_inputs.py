"""Verify the checkout separately from each calculation's inputs."""
import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def check(action):
    plan = json.loads((ROOT / "configs/replay.json").read_text(encoding="utf8"))
    with (ROOT / "MANIFEST.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    records = {r["path"]: r for r in rows}
    if len(records) != len(rows) or not records:
        raise ValueError("Invalid file inventory")
    selected = set(records) if action in ("verify", "reproduce") else set(plan[action])
    selected.update(["configs/replay.json", "run.py", "replay_inputs.py"])
    for name in sorted(selected):
        record = records[name]
        path = ROOT / name
        if not path.resolve().is_relative_to(ROOT) or path.is_symlink() or not path.is_file():
            raise ValueError(f"Missing or unsafe file: {name}")
        if (path.stat().st_size != int(record["bytes"])
                or hashlib.sha256(path.read_bytes()).hexdigest() != record["sha256"]):
            raise ValueError(f"Digest mismatch: {name}")
    print(f"Checked {len(selected)} files for {action}", flush=True)
    return plan
