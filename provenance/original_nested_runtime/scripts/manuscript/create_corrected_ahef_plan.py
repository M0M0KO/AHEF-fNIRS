#!/usr/bin/env python3
"""Generate the audited-identity AHEF submission-remediation server plan."""

from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
from pathlib import Path
from typing import Any, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.hemobasis_dataset import verify_embedded_payload_hash  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parallel-jobs", type=int, default=8)
    parser.add_argument(
        "--plan-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs/reports/final_corrected_ahef_plan",
    )
    parser.add_argument("--cache-root", default="data/processed/v8_hemobasis")
    parser.add_argument("--runs-root", default="outputs/final_corrected_ahef")
    parser.add_argument("--logs-dir", default="outputs/logs_final_corrected_ahef")
    parser.add_argument("--summary-dir", default="outputs/reports/final_corrected_ahef")
    parser.add_argument(
        "--protocol-manifest",
        type=Path,
        default=PROJECT_ROOT / "docs/experiments/final_corrected_ahef_protocol_manifest.json",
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
        f"Corrected AHEF plan: training_jobs={report['training_jobs']} "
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
    setup_id = "corrected_ahef_00_setup"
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
            '"$PYTHON" -m unittest tests.test_v8_hemobasis_anchor tests.test_final_corrected_ahef -v',
        ],
    )
    rows.append(row(setup_id, "setup", setup_log, setup, "source, cache and unit-test audit"))

    probe = plan_dir / "02_probe.sh"
    probe_id = "corrected_ahef_01_probe"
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
                runs_root="temp/final_corrected_ahef_probe",
                mode="smoke",
                force=True,
            ),
            runner_command(
                dataset="hefmi_ich_patient",
                patient="HEFMI-P01",
                cache_root=cache_root,
                runs_root="temp/final_corrected_ahef_probe",
                mode="smoke",
                force=True,
            )
        ],
    )
    rows.append(row(probe_id, "probe", probe_log, probe, "NITRC and corrected HEFMI real-data smoke"))

    jobs: list[Path] = []
    for dataset in manifest["source_contract"]["datasets"]:
        patients = identity["datasets"]["identity_sources"][dataset]["patient_ids"]
        if len(patients) != int(manifest["source_contract"]["datasets"][dataset]["patients"]):
            raise ValueError(f"patient count changed for {dataset}")
        for patient in patients:
            step_id = f"corrected_ahef__{dataset}__{patient}"
            log_path = f"{logs_dir}/{step_id}.log"
            script = job_dir / f"{step_id}.sh"
            command = runner_command(
                dataset=dataset,
                patient=str(patient),
                cache_root=cache_root,
                runs_root=runs_root,
                mode="formal",
                force=False,
            )
            write_wrapped(script, step_id=step_id, log_path=log_path, commands=[command])
            jobs.append(script)
            rows.append(
                row(
                    step_id,
                    "training",
                    log_path,
                    script,
                    f"{dataset} {patient} corrected AHEF and matched benchmarks",
                    dataset=dataset,
                    target_patient=str(patient),
                    model_key="corrected_ahef_benchmark_suite",
                    seed=2024,
                )
            )

    parallel = plan_dir / "03_run_parallel.sh"
    parallel.write_text(
        f'''#!/usr/bin/env bash
set -euo pipefail
cd "${{STGT_PROJECT_ROOT:-$PWD}}"
find {shlex.quote(job_dir.as_posix())} -maxdepth 1 -name '*.sh' -print0 \
  | sort -z \
  | xargs -0 -n 1 -P {parallel_jobs} bash
''',
        encoding="utf-8",
    )
    parallel.chmod(0o755)

    finalize = plan_dir / "04_finalize.sh"
    finalize_id = "corrected_ahef_99_finalize"
    finalize_log = f"{logs_dir}/{finalize_id}.log"
    write_wrapped(
        finalize,
        step_id=finalize_id,
        log_path=finalize_log,
        commands=[
            " ".join(
                [
                    '"$PYTHON"',
                    "scripts/manuscript/summarize_corrected_ahef.py",
                    "--runs-root",
                    shlex.quote(runs_root),
                    "--output-dir",
                    shlex.quote(summary_dir),
                ]
            )
        ],
    )
    rows.append(row(finalize_id, "finalize", finalize_log, finalize, "probability and patient-statistics audit"))
    run_all = plan_dir / "run_all.sh"
    run_all.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        + "\n".join(f"bash {shlex.quote(path.as_posix())}" for path in (setup, probe, parallel, finalize))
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
        "corrected_cache_only": all("data/processed/v8_hemobasis" in value for value in commands),
        "legacy_subject_ids_absent": all("sub-" not in value for value in commands),
        "resume_enabled": all("--resume" in value for value in commands),
        "unique_step_ids": len({item["step_id"] for item in rows}) == len(rows),
    }
    audit["passed"] = all(
        (
            audit["expected_training_jobs"] == audit["observed_training_jobs"],
            audit["expected_total_steps"] == audit["observed_total_steps"],
            audit["formal_seed_2024"],
            audit["corrected_cache_only"],
            audit["legacy_subject_ids_absent"],
            audit["resume_enabled"],
            audit["unique_step_ids"],
        )
    )
    (plan_dir / "server_run_plan_audit.json").write_text(
        json.dumps(audit, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if not audit["passed"]:
        raise RuntimeError(f"corrected AHEF plan failed audit: {audit}")
    return {"training_jobs": len(jobs), "total_steps": len(rows)}


def runner_command(
    *, dataset: str, patient: str, cache_root: str, runs_root: str, mode: str, force: bool
) -> str:
    tail = "--force" if force else "--resume"
    return " ".join(
        [
            '"$PYTHON"',
            "scripts/manuscript/run_corrected_ahef_loso.py",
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
            "--mlp-device cuda",
            tail,
        ]
    )


def write_wrapped(path: Path, *, step_id: str, log_path: str, commands: Sequence[str]) -> None:
    done = Path(log_path).with_suffix(".done").as_posix()
    failed = Path(log_path).with_suffix(".failed").as_posix()
    body = "\n".join(commands)
    path.write_text(
        f'''#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${{STGT_PROJECT_ROOT:-$PWD}}"
PYTHON="${{STGT_PYTHON:-python}}"
cd "$PROJECT_ROOT"
mkdir -p "$(dirname {shlex.quote(log_path)})"
rm -f {shlex.quote(done)} {shlex.quote(failed)}
set +e
(
  set -euo pipefail
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] START {step_id}"
  {body}
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] END {step_id}"
) 2>&1 | tee {shlex.quote(log_path)}
status=${{PIPESTATUS[0]}}
set -e
if [[ "$status" -eq 0 ]]; then printf '0\n' > {shlex.quote(done)}; else printf '%s\n' "$status" > {shlex.quote(failed)}; fi
exit "$status"
''',
        encoding="utf-8",
    )
    path.chmod(0o755)


def row(step_id: str, phase: str, log_path: str, script: Path, description: str, **extra: Any) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "phase": phase,
        "enabled": "true",
        "description": description,
        "log_path": log_path,
        "script_path": script.as_posix(),
        "dataset": extra.get("dataset", ""),
        "target_patient": extra.get("target_patient", ""),
        "model_key": extra.get("model_key", ""),
        "seed": extra.get("seed", ""),
    }


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    raise SystemExit(main())
