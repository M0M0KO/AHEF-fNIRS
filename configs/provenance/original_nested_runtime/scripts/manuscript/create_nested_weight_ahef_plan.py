#!/usr/bin/env python3
"""Create the server plan for training-only nested AHEF weight selection."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.manuscript.create_corrected_ahef_plan import (  # noqa: E402
    row,
    write_csv,
    write_wrapped,
)
from src.data.hemobasis_dataset import verify_embedded_payload_hash  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parallel-jobs", type=int, default=8)
    parser.add_argument(
        "--plan-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/reports/nested_weight_ahef_plan",
    )
    parser.add_argument("--cache-root", default="data/processed/v8_hemobasis")
    parser.add_argument("--runs-root", default="outputs/nested_weight_ahef")
    parser.add_argument("--logs-dir", default="outputs/logs_nested_weight_ahef")
    parser.add_argument("--summary-dir", default="outputs/reports/nested_weight_ahef")
    parser.add_argument(
        "--protocol-manifest",
        type=Path,
        default=PROJECT_ROOT / "docs/experiments/nested_weight_ahef_protocol_manifest.json",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    manifest = json.loads(args.protocol_manifest.resolve().read_text(encoding="utf-8"))
    protocol_sha256 = verify_embedded_payload_hash(manifest, field="protocol_sha256")
    report = create_plan(
        plan_dir=args.plan_dir.resolve(),
        manifest=manifest,
        protocol_sha256=protocol_sha256,
        parallel_jobs=args.parallel_jobs,
        cache_root=args.cache_root,
        runs_root=args.runs_root,
        logs_dir=args.logs_dir,
        summary_dir=args.summary_dir,
    )
    print(
        f"Nested-weight AHEF plan: training_jobs={report['training_jobs']} "
        f"total_steps={report['total_steps']} audit=PASS"
    )
    return 0


def create_plan(
    *,
    plan_dir: Path,
    manifest: dict[str, Any],
    protocol_sha256: str,
    parallel_jobs: int,
    cache_root: str,
    runs_root: str,
    logs_dir: str,
    summary_dir: str,
) -> dict[str, int]:
    if parallel_jobs < 1:
        raise ValueError("parallel-jobs must be positive")
    plan_dir.mkdir(parents=True, exist_ok=True)
    job_dir = plan_dir / "jobs"
    job_dir.mkdir(parents=True, exist_ok=True)
    for path in job_dir.glob("*.sh"):
        path.unlink()

    identity_path = PROJECT_ROOT / manifest["source_contract"]["identity_reference"]["path"]
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []

    setup = plan_dir / "01_setup.sh"
    setup_id = "nested_ahef_00_setup"
    setup_log = f"{logs_dir}/{setup_id}.log"
    write_wrapped(
        setup,
        step_id=setup_id,
        log_path=setup_log,
        commands=[
            'test -x "$PYTHON"',
            f"test -d {shlex.quote(cache_root)}",
            '"$PYTHON" -m pip check',
            '"$PYTHON" -m compileall -q src scripts tests',
            '"$PYTHON" -m unittest tests.test_nested_weight_ahef -v',
        ],
    )
    rows.append(row(setup_id, "setup", setup_log, setup, "source, cache and nested-protocol audit"))

    probe = plan_dir / "02_probe.sh"
    probe_id = "nested_ahef_01_probe"
    probe_log = f"{logs_dir}/{probe_id}.log"
    write_wrapped(
        probe,
        step_id=probe_id,
        log_path=probe_log,
        commands=[
            runner_command(
                dataset="nitrc_stroke_nirs",
                patient="Subject1",
                cache_root=cache_root,
                runs_root="temp/nested_weight_ahef_probe",
                mode="smoke",
                force=True,
            ),
            runner_command(
                dataset="hefmi_ich_patient",
                patient="HEFMI-P01",
                cache_root=cache_root,
                runs_root="temp/nested_weight_ahef_probe",
                mode="smoke",
                force=True,
            ),
        ],
    )
    rows.append(row(probe_id, "probe", probe_log, probe, "two-cohort nested split smoke"))

    jobs: list[Path] = []
    for dataset in manifest["source_contract"]["datasets"]:
        patients = identity["datasets"]["identity_sources"][dataset]["patient_ids"]
        expected = int(manifest["source_contract"]["datasets"][dataset]["patients"])
        if len(patients) != expected:
            raise ValueError(f"patient count changed for {dataset}")
        for patient in patients:
            target = str(patient)
            step_id = f"nested_ahef__{dataset}__{target}"
            log_path = f"{logs_dir}/{step_id}.log"
            script = job_dir / f"{step_id}.sh"
            write_wrapped(
                script,
                step_id=step_id,
                log_path=log_path,
                commands=[
                    runner_command(
                        dataset=dataset,
                        patient=target,
                        cache_root=cache_root,
                        runs_root=runs_root,
                        mode="formal",
                        force=False,
                    )
                ],
            )
            jobs.append(script)
            rows.append(
                row(
                    step_id,
                    "training",
                    log_path,
                    script,
                    f"{dataset} {target} nested training-only fusion weight",
                    dataset=dataset,
                    target_patient=target,
                    model_key="nested_weight_ahef",
                    seed=2024,
                )
            )

    parallel = plan_dir / "03_run_parallel.sh"
    parallel.write_text(
        f'''#!/usr/bin/env bash
set -euo pipefail
cd "${{STGT_PROJECT_ROOT:-$PWD}}"
find {shlex.quote(job_dir.as_posix())} -maxdepth 1 -name '*.sh' -print0 \\
  | sort -z \\
  | xargs -0 -n 1 -P {parallel_jobs} bash
''',
        encoding="utf-8",
    )
    parallel.chmod(0o755)

    finalize = plan_dir / "04_finalize.sh"
    finalize_id = "nested_ahef_99_finalize"
    finalize_log = f"{logs_dir}/{finalize_id}.log"
    write_wrapped(
        finalize,
        step_id=finalize_id,
        log_path=finalize_log,
        commands=[
            " ".join(
                [
                    '"$PYTHON"',
                    "scripts/manuscript/summarize_nested_weight_ahef.py",
                    "--runs-root",
                    shlex.quote(runs_root),
                    "--output-dir",
                    shlex.quote(summary_dir),
                ]
            )
        ],
    )
    rows.append(row(finalize_id, "finalize", finalize_log, finalize, "nested-weight statistics audit"))

    run_all = plan_dir / "run_all.sh"
    run_all.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        + "\n".join(
            f"bash {shlex.quote(path.as_posix())}" for path in (setup, probe, parallel, finalize)
        )
        + "\n",
        encoding="utf-8",
    )
    run_all.chmod(0o755)
    write_csv(plan_dir / "server_run_plan.csv", rows)

    expected_jobs = int(manifest["completion_gate"]["expected_folds"])
    commands = [path.read_text(encoding="utf-8") for path in jobs]
    audit = {
        "protocol_sha256": protocol_sha256,
        "expected_training_jobs": expected_jobs,
        "observed_training_jobs": len(jobs),
        "expected_total_steps": expected_jobs + 3,
        "observed_total_steps": len(rows),
        "formal_seed_2024": all("--seed 2024 --mode formal" in value for value in commands),
        "nested_runner_only": all("run_nested_weight_ahef_loso.py" in value for value in commands),
        "resume_enabled": all("--resume" in value for value in commands),
        "unique_step_ids": len({item["step_id"] for item in rows}) == len(rows),
    }
    audit["passed"] = all(
        (
            audit["expected_training_jobs"] == audit["observed_training_jobs"],
            audit["expected_total_steps"] == audit["observed_total_steps"],
            audit["formal_seed_2024"],
            audit["nested_runner_only"],
            audit["resume_enabled"],
            audit["unique_step_ids"],
        )
    )
    (plan_dir / "server_run_plan_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not audit["passed"]:
        raise RuntimeError(f"nested-weight AHEF plan failed audit: {audit}")
    return {"training_jobs": len(jobs), "total_steps": len(rows)}


def runner_command(
    *,
    dataset: str,
    patient: str,
    cache_root: str,
    runs_root: str,
    mode: str,
    force: bool,
) -> str:
    tail = "--force" if force else "--resume"
    return " ".join(
        [
            '"$PYTHON"',
            "scripts/manuscript/run_nested_weight_ahef_loso.py",
            "--dataset",
            shlex.quote(dataset),
            "--target-patient",
            shlex.quote(patient),
            "--seed 2024 --mode",
            mode,
            "--cache-root",
            shlex.quote(cache_root),
            "--output-root",
            shlex.quote(runs_root),
            tail,
        ]
    )


if __name__ == "__main__":
    raise SystemExit(main())
