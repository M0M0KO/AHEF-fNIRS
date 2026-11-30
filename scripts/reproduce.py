"""Rebuild tables, figures and scores from released study outputs."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def run(command: list[str], cwd: Path = ROOT) -> None:
    print('RUN', ' '.join(str(x) for x in command), flush=True)
    subprocess.run([str(x) for x in command], cwd=cwd, check=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['tables', 'figures', 'nested', 'antialias'])
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--dpi', type=int, default=300)
    args = parser.parse_args()
    output = args.output_root.resolve()
    protected = [ROOT/'results', ROOT/'configs', ROOT/'src', ROOT/'provenance']
    if output == ROOT or any(output.is_relative_to(p.resolve()) for p in protected):
        parser.error('Use a separate generated-output directory, not a retained evidence/source tree.')
    output.mkdir(parents=True, exist_ok=True)
    analysis = output/'analysis_outputs'
    if args.stage == 'tables':
        run([sys.executable, 'scripts/manuscript/generate_manuscript_tables.py', '--output-dir', str(analysis)])
        run([sys.executable, 'scripts/ahef/compile_supplementary_analyses.py',
             '--patient-results', 'results/patient_sensitivity',
             '--healthy-results', 'results/healthy_cohort_sensitivity',
             '--released-doxy-results', 'results/signal_definition_sensitivity',
             '--analysis-dir', str(analysis), '--output-dir', str(output/'supplementary_analyses')])
        run([sys.executable, 'scripts/manuscript/summarize_outer_training_prior.py',
             '--output-dir', str(analysis)])
        run([sys.executable, 'scripts/manuscript/classwise_nitrc_decomposition.py',
             str(ROOT), str(analysis/'classwise_nitrc_decomposition.csv')])
    elif args.stage == 'figures':
        if not analysis.exists():
            parser.error('Run the tables stage with this output root first.')
        run([sys.executable, 'scripts/manuscript/generate_manuscript_figures.py',
             '--analysis-dir', str(analysis), '--output-dir', str(output/'figures'), '--dpi', str(args.dpi)])
    elif args.stage == 'nested':
        run([sys.executable, 'scripts/verify_nested_recovery.py', '--output', str(output/'nested_check.json')])
        legacy = ROOT/'provenance/original_nested_runtime'
        run([sys.executable, 'scripts/manuscript/summarize_nested_weight_ahef.py',
             '--runs-root', str(ROOT/'results/reported_results/nested_weight_runs'),
             '--output-dir', str(output/'nested_tables')], cwd=legacy)
    else:
        run([sys.executable, 'scripts/ahef/rescore_released_antialias.py',
             '--output-dir', str(output/'antialias')])
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
