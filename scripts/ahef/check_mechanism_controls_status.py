#!/usr/bin/env python3
"""Check resumable AHEF fold status from the analysis task file."""

from __future__ import annotations

import argparse
import csv
from collections import Counter
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--task-file",
        type=Path,
        default=Path("outputs/reports/ahef_mechanism_controls/tasks.tsv"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/reports/ahef_mechanism_controls"),
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=Path("outputs/logs_ahef_mechanism_controls"),
    )
    parser.add_argument(
        "--status-csv",
        type=Path,
        default=Path("outputs/reports/ahef_mechanism_controls/status.csv"),
    )
    parser.add_argument(
        "--status-md",
        type=Path,
        default=Path("outputs/reports/ahef_mechanism_controls/status.md"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rows = inspect_status(args.task_file, args.output_dir, args.log_dir)
    counts = Counter(row["status"] for row in rows)
    args.status_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.status_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["dataset", "test_subject", "status"])
        writer.writeheader()
        writer.writerows(rows)
    args.status_md.write_text(render_markdown(rows, counts), encoding="utf-8")
    summary = ", ".join(f"{status}={counts[status]}" for status in ("completed", "failed", "incomplete", "pending") if counts[status])
    print(f"AHEF mechanism-control status: {summary or 'no tasks'}")
    print(f"Wrote: {args.status_md}")
    return 1 if counts["failed"] else 0


def inspect_status(task_file: Path, output_dir: Path, log_dir: Path) -> list[dict[str, str | int]]:
    if not task_file.is_file():
        raise FileNotFoundError(f"missing AHEF task file: {task_file}")
    rows = []
    for line in task_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        dataset, subject = line.split("\t", maxsplit=1)
        safe = subject.replace("/", "_").replace("\\", "_")
        fold_dir = output_dir / "folds" / dataset / safe
        result = fold_dir / "result.json"
        probabilities = fold_dir / "probabilities.npz"
        log = log_dir / f"{dataset}_{safe}.log"
        failed = log_dir / f"{dataset}_{safe}.failed"
        if failed.is_file():
            status = "failed"
        elif result.is_file() and probabilities.is_file() and result.stat().st_size > 0 and probabilities.stat().st_size > 0:
            status = "completed"
        elif log.is_file() and log.stat().st_size > 0:
            status = "incomplete"
        else:
            status = "pending"
        rows.append(
            {
                "dataset": dataset,
                "test_subject": subject,
                "status": status,
                "result_bytes": result.stat().st_size if result.is_file() else 0,
                "probability_bytes": probabilities.stat().st_size if probabilities.is_file() else 0,
                "log_bytes": log.stat().st_size if log.is_file() else 0,
            }
        )
    return rows


def render_markdown(rows: list[dict[str, str | int]], counts: Counter[str]) -> str:
    lines = [
        "# AHEF Mechanism-Control Status",
        "",
        f"- Completed: `{counts['completed']}`",
        f"- Failed: `{counts['failed']}`",
        f"- Incomplete: `{counts['incomplete']}`",
        f"- Pending: `{counts['pending']}`",
        "",
        "| Dataset | Subject | Status | Result bytes | Probability bytes | Log bytes |",
        "| --- | --- | --- | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['dataset']} | {row['test_subject']} | {row['status']} | "
            f"{row['result_bytes']} | {row['probability_bytes']} | {row['log_bytes']} |"
        )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    raise SystemExit(main())
