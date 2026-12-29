"""Offline checks from the public checkout. Never trains a model."""
import argparse
import os
import json
from replay_inputs import check
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent


def run(*args):
    subprocess.run([sys.executable, "-B", *args], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["verify", "statistics", "figures", "reproduce", "prepare"])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    os.environ["PYTHONPATH"] = os.pathsep.join((str(ROOT), str(ROOT / "src")))
    plan = check(args.action)
    if args.action in ("verify", "reproduce"):
        run("scripts/check_release.py")
    if args.action == "verify":
        return
    if args.out:
        output = args.out.resolve()
        if output.is_relative_to(ROOT) and not output.is_relative_to(ROOT / "outputs"):
            parser.error("Choose a new folder outside the checkout or under outputs")
        output.mkdir(parents=True, exist_ok=False)
    else:
        output = Path(tempfile.mkdtemp(prefix="analysis-"))
    print(output, flush=True)
    if args.action == "prepare":
        (output / "replay.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
        return
    run("scripts/rescore_predictions.py")
    run("scripts/reproduce.py", "tables", "--output-root", output)
    import csv
    import math
    for path in sorted((output / "analysis_outputs").glob("*.csv")):
        saved = ROOT / "results/analysis_outputs" / path.name
        with path.open(encoding="utf-8-sig") as one, saved.open(encoding="utf-8-sig") as two:
            for i, (left, right) in enumerate(zip(csv.reader(one), csv.reader(two), strict=True)):
                for x, y in zip(left, right, strict=True):
                    if x != y and not math.isclose(float(x), float(y), rel_tol=0, abs_tol=1e-9):
                        raise ValueError(f"{path.name} row {i}: mismatch")
    if len(list((output / "analysis_outputs").glob("*.csv"))) != 13:
        raise ValueError("Unexpected analysis table count")
    if args.action in ("figures", "reproduce"):
        run("scripts/reproduce.py", "figures", "--output-root", output, "--dpi", "100")


if __name__ == "__main__":
    main()
