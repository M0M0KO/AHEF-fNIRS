#!/usr/bin/env python3
"""Generate the prespecified three-seed multiscale TCN analysis plan."""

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
        default=PROJECT_ROOT / "outputs" / "reports" / "multiscale_tcn_patient_loso_plan",
    )
    parser.add_argument(
        "--closure-manifest",
        type=Path,
        default=PROJECT_ROOT / "configs/multiscale_tcn_baseline_protocol.json",
    )
    parser.add_argument("--cache-root", default="data/processed/ahef_event_cache")
    parser.add_argument("--runs-root", default="outputs/multiscale_tcn_patient_loso")
    parser.add_argument("--logs-dir", default="outputs/logs_multiscale_tcn_patient_loso")
    parser.add_argument(
        "--summary-dir", default="outputs/reports/multiscale_tcn_patient_loso"
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.parallel_jobs < 1:
        raise ValueError("parallel-jobs must be positive")
    closure = json.loads(args.closure_manifest.resolve().read_text(encoding="utf-8"))
    closure_sha256 = verify_embedded_payload_hash(closure, field="protocol_sha256")
    runner_path = PROJECT_ROOT / str(closure["runner_protocol"]["path"])
    runner = json.loads(runner_path.read_text(encoding="utf-8"))
    runner_sha256 = verify_embedded_payload_hash(runner, field="protocol_sha256")
    if runner_sha256 != str(closure["runner_protocol"]["protocol_sha256"]):
        raise ValueError("closure and runner protocol hashes differ")
    report = create_plan(
        plan_dir=args.plan_dir.resolve(),
        closure=closure,
        runner=runner,
        closure_sha256=closure_sha256,
        parallel_jobs=args.parallel_jobs,
        cache_root=args.cache_root,
        runs_root=args.runs_root,
        logs_dir=args.logs_dir,
        summary_dir=args.summary_dir,
    )
    print(
        "Multiscale TCN plan: "
        f"training_jobs={report['training_jobs']} total_steps={report['total_steps']} "
        f"parallel={args.parallel_jobs} validation=PASS"
    )
    print(f"Wrote: {args.plan_dir.resolve()}")
    return 0


def create_plan(
    *,
    plan_dir: Path,
    closure: dict[str, Any],
    runner: dict[str, Any],
    closure_sha256: str,
    parallel_jobs: int,
    cache_root: str,
    runs_root: str,
    logs_dir: str,
    summary_dir: str,
) -> dict[str, Any]:
    plan_dir.mkdir(parents=True, exist_ok=True)
    job_dir = plan_dir / "jobs"
    job_dir.mkdir(parents=True, exist_ok=True)
    for stale in job_dir.glob("*.sh"):
        stale.unlink()

    model_key = str(closure["model"]["model_key"])
    if model_key != "flat_multiscale_tcn":
        raise ValueError("the closure plan permits only flat_multiscale_tcn")
    seeds = tuple(int(value) for value in closure["training"]["seeds"])
    if seeds != (2024, 2025, 2026):
        raise ValueError("the closure seeds must remain (2024, 2025, 2026)")
    identity_path = PROJECT_ROOT / runner["datasets"]["identity_reference"]["path"]
    identity = json.loads(identity_path.read_text(encoding="utf-8"))
    datasets = (
        str(closure["datasets"]["primary"]),
        str(closure["datasets"]["clinical_directional_replication"]),
    )

    rows: list[dict[str, Any]] = []
    setup_id = "flat_tcn_00_setup"
    setup_script = plan_dir / "01_setup.sh"
    setup_log = f"{logs_dir}/{setup_id}.log"
    _write_wrapped_script(
        setup_script,
        step_id=setup_id,
        log_path=setup_log,
        commands=_setup_commands(cache_root),
    )
    rows.append(_row(setup_id, "setup", setup_log, setup_script, "environment and protocol validation"))

    probe_id = "flat_tcn_01_probe"
    probe_script = plan_dir / "02_h100_probe.sh"
    probe_log = f"{logs_dir}/{probe_id}.log"
    _write_wrapped_script(
        probe_script,
        step_id=probe_id,
        log_path=probe_log,
        commands=_probe_commands(cache_root),
    )
    rows.append(_row(probe_id, "probe", probe_log, probe_script, "two real-data smoke folds"))

    training_scripts: list[Path] = []
    for dataset in datasets:
        patients = identity["datasets"]["identity_sources"][dataset]["patient_ids"]
        expected = int(closure["datasets"]["expected_patient_counts"][dataset])
        if len(patients) != expected:
            raise ValueError(f"{dataset} patient count changed: {len(patients)} != {expected}")
        for seed in seeds:
            for patient in patients:
                step_id = f"flat_tcn__{dataset}__{patient}__seed_{seed}"
                log_path = f"{logs_dir}/{step_id}.log"
                script_path = job_dir / f"{step_id}.sh"
                command = _runner_command(
                    dataset=dataset,
                    patient=str(patient),
                    seed=seed,
                    cache_root=cache_root,
                    runs_root=runs_root,
                )
                _write_wrapped_script(
                    script_path,
                    step_id=step_id,
                    log_path=log_path,
                    commands=[command],
                )
                training_scripts.append(script_path)
                rows.append(
                    _row(
                        step_id,
                        "training",
                        log_path,
                        script_path,
                        f"{dataset} {patient} flat TCN seed={seed}",
                        dataset=dataset,
                        target_patient=str(patient),
                        model_key=model_key,
                        seed=seed,
                    )
                )

    parallel_script = plan_dir / "03_run_parallel.sh"
    _write_parallel_script(parallel_script, job_dir, parallel_jobs)
    finalize_id = "flat_tcn_99_finalize"
    finalize_script = plan_dir / "04_finalize.sh"
    finalize_log = f"{logs_dir}/{finalize_id}.log"
    _write_wrapped_script(
        finalize_script,
        step_id=finalize_id,
        log_path=finalize_log,
        commands=[
            " ".join(
                [
                    '"$PYTHON"',
                    "scripts/manuscript/summarize_multiscale_tcn_baseline.py",
                    "--runs-root",
                    shlex.quote(runs_root),
                    "--output-dir",
                    shlex.quote(summary_dir),
                    "--mode formal",
                ]
            )
        ],
    )
    rows.append(_row(finalize_id, "finalize", finalize_log, finalize_script, "independent aggregate validation"))
    _write_run_all(
        plan_dir / "run_all.sh",
        (setup_script, probe_script, parallel_script, finalize_script),
    )
    _write_plan_csv(plan_dir / "server_run_plan.csv", rows)

    expected_training = int(closure["expected_outputs"]["training_rows"])
    commands = [path.read_text(encoding="utf-8") for path in training_scripts]
    audit = {
        "closure_protocol_sha256": closure_sha256,
        "model_key": model_key,
        "seeds": list(seeds),
        "parallel_jobs": parallel_jobs,
        "expected_training_jobs": expected_training,
        "observed_training_jobs": len(training_scripts),
        "expected_total_steps": expected_training + 3,
        "observed_total_steps": len(rows),
        "formal_commands": all("--mode formal" in command for command in commands),
        "flat_only": all("--model-key flat_multiscale_tcn" in command for command in commands),
        "factorized_forbidden": all("factorized_laterality_tcn" not in command for command in commands),
        "no_training_overrides": all(
            token not in command
            for command in commands
            for token in ("--epochs", "--learning-rate", "--max-events-per-patient")
        ),
        "all_resume_enabled": all("--resume" in command for command in commands),
        "unique_step_ids": len({row["step_id"] for row in rows}) == len(rows),
    }
    audit["passed"] = all(
        (
            audit["expected_training_jobs"] == audit["observed_training_jobs"],
            audit["expected_total_steps"] == audit["observed_total_steps"],
            audit["formal_commands"],
            audit["flat_only"],
            audit["factorized_forbidden"],
            audit["no_training_overrides"],
            audit["all_resume_enabled"],
            audit["unique_step_ids"],
        )
    )
    _write_json(plan_dir / "server_run_plan_audit.json", audit)
    if not audit["passed"]:
        raise RuntimeError(f"generated flat TCN plan failed audit: {audit}")
    return {"training_jobs": len(training_scripts), "total_steps": len(rows)}


def _setup_commands(cache_root: str) -> list[str]:
    return [
        'test -x "$PYTHON"',
        f"test -d {shlex.quote(cache_root)}",
        '"$PYTHON" -m pip check',
        '"$PYTHON" -c \'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0)); assert torch.cuda.is_available()\'',
        '"$PYTHON" -m compileall -q src scripts tests',
        '"$PYTHON" -m unittest tests.test_multiscale_tcn tests.test_multiscale_tcn_baseline -v',
    ]


def _probe_commands(cache_root: str) -> list[str]:
    commands = []
    for dataset, patient in (("nitrc_stroke_nirs", "Subject1"), ("hefmi_ich_patient", "HEFMI-P01")):
        commands.append(
            " ".join(
                [
                    '"$PYTHON"',
                    "scripts/tcn/run_multiscale_tcn_loso.py",
                    "--dataset",
                    dataset,
                    "--target-patient",
                    patient,
                    "--model-key flat_multiscale_tcn",
                    "--seed 2024 --mode smoke --epochs 2 --min-epochs 1 --patience 2",
                    "--batch-size 256 --device cuda --amp --amp-dtype bfloat16 --tf32",
                    "--max-events-per-patient 24",
                    "--cache-root",
                    shlex.quote(cache_root),
                    "--output-root temp/multiscale_tcn_probe --force",
                ]
            )
        )
    return commands


def _runner_command(*, dataset: str, patient: str, seed: int, cache_root: str, runs_root: str) -> str:
    return " ".join(
        [
            '"$PYTHON"',
            "scripts/tcn/run_multiscale_tcn_loso.py",
            "--dataset",
            shlex.quote(dataset),
            "--target-patient",
            shlex.quote(patient),
            "--model-key flat_multiscale_tcn",
            "--seed",
            str(seed),
            "--mode formal",
            "--cache-root",
            shlex.quote(cache_root),
            "--output-root",
            shlex.quote(runs_root),
            "--device cuda --amp --amp-dtype bfloat16 --tf32 --resume",
        ]
    )


def _write_wrapped_script(path: Path, *, step_id: str, log_path: str, commands: Sequence[str]) -> None:
    done_path = Path(log_path).with_suffix(".done").as_posix()
    failed_path = Path(log_path).with_suffix(".failed").as_posix()
    body = "\n".join(commands)
    path.write_text(
        f'''#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${{AHEF_PROJECT_ROOT:?set AHEF_PROJECT_ROOT to the repository path}}"
PYTHON="${{AHEF_PYTHON:-$PROJECT_ROOT/.venv/bin/python}}"
cd "$PROJECT_ROOT"
mkdir -p "$(dirname {shlex.quote(log_path)})"
rm -f {shlex.quote(failed_path)} {shlex.quote(done_path)}
set +e
(
  set -euo pipefail
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] START {step_id}"
  {body}
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] END {step_id}"
) 2>&1 | tee {shlex.quote(log_path)}
status=${{PIPESTATUS[0]}}
set -e
if [[ "$status" -eq 0 ]]; then
  printf '0\n' > {shlex.quote(done_path)}
else
  printf '%s\n' "$status" > {shlex.quote(failed_path)}
fi
exit "$status"
''',
        encoding="utf-8",
    )
    path.chmod(0o755)


def _write_parallel_script(path: Path, job_dir: Path, parallel_jobs: int) -> None:
    path.write_text(
        f'''#!/usr/bin/env bash
set -euo pipefail
PROJECT_ROOT="${{AHEF_PROJECT_ROOT:?set AHEF_PROJECT_ROOT to the repository path}}"
cd "$PROJECT_ROOT"
find {shlex.quote(job_dir.as_posix())} -maxdepth 1 -name '*.sh' -print0 \
  | sort -z \
  | xargs -0 -n 1 -P {parallel_jobs} bash
''',
        encoding="utf-8",
    )
    path.chmod(0o755)


def _write_run_all(path: Path, scripts: Sequence[Path]) -> None:
    path.write_text(
        "#!/usr/bin/env bash\nset -euo pipefail\n"
        + "\n".join(f"bash {shlex.quote(script.as_posix())}" for script in scripts)
        + "\n",
        encoding="utf-8",
    )
    path.chmod(0o755)


def _row(step_id: str, phase: str, log_path: str, script_path: Path, description: str, **extra: Any) -> dict[str, Any]:
    return {
        "step_id": step_id,
        "phase": phase,
        "enabled": "true",
        "description": description,
        "log_path": log_path,
        "script_path": script_path.as_posix(),
        "dataset": extra.get("dataset", ""),
        "target_patient": extra.get("target_patient", ""),
        "model_key": extra.get("model_key", ""),
        "seed": extra.get("seed", ""),
    }


def _write_plan_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
