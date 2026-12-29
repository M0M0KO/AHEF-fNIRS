# Full reproduction workflow

[Original commands run in the prepared directory · 原工程命令在还原目录执行](layout.md)

[English](../README.md) · [中文](../README.zh-CN.md) · [Methods](methods.md) · [Figures and analyses](results-map.md) · [Reproduction guide](reproduction.md) · [Data sources](data-availability.md) · [Downloads](../DOWNLOADS.md)

To work from saved predictions, follow the [reproduction guide](reproduction.md). The steps below start with raw recordings and include model training.

## 1. Create the environment

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install [requirements-gpu-cu128.txt](../configs/environment/requirements-gpu-cu128.txt) when running the multiscale TCN on a
compatible NVIDIA system.

## 2. Place the public datasets

Download the four public resources listed in [DATA_SOURCES.md](DATA_SOURCES.md) and place
them under `data/raw/`. HEFMI-ICH supplies separate patient and healthy
cohorts, giving five analysis cohorts in total. The repository does not
contain raw recordings.

## 3. Build event caches

The NITRC patient analysis and the multiscale TCN use the same half-open
[0, 15) s, 2 Hz event tensors:

```bash
python scripts/data/build_ahef_event_cache.py
```

The command above builds both patient caches using the released participant
manifests. Build the HEFMI healthy cache from the validated participant mapping,
retaining the same 2-Hz event grid and HemoBasis cache schema:

```bash
python scripts/ahef/build_hefmi_cohort_cache.py \
  --identity-csv results/hefmi_identity_validation/hefmi_epoch_identity.csv \
  --raw-root data/raw \
  --cohort healthy \
  --output data/processed/ahef_event_cache/hefmi_ich_healthy.npz
```

FineMI and Shin 2017A use cohort-specific readers and the same fixed HRF/FIR
feature definitions:

```bash
python scripts/data/build_fine_mi_event_cache.py
python scripts/data/build_shin_2017_event_cache.py
```

## 4. Run AHEF and matched controls

For NITRC and HEFMI-ICH, run one outer fold for each patient listed in
[configs/patient_identity_manifest.json](../configs/patient_identity_manifest.json). For example:

```bash
python scripts/manuscript/run_ahef_loso.py \
  --dataset nitrc_stroke_nirs \
  --target-patient Subject1 \
  --output-root outputs/ahef_patient_loso
```

[scripts/manuscript/create_ahef_loso_plan.py](../scripts/manuscript/create_ahef_loso_plan.py) generates a parallel shell plan
for all 35 patient folds. Set `AHEF_PROJECT_ROOT` and, when needed,
`AHEF_PYTHON` before running the generated plan.

The protocol-matched HEFMI healthy cohort uses the HemoBasis sensitivity runner,
the same schema as the cache builder, and participant-level holdout:

```bash
python scripts/ahef/run_sensitivity_analyses.py \
  --datasets hefmi_ich_healthy \
  --cache-root data/processed/ahef_event_cache \
  --output-dir outputs/hefmi_healthy \
  --write-task-file outputs/hefmi_healthy_tasks.tsv

python scripts/ahef/run_sensitivity_analyses.py \
  --dataset hefmi_ich_healthy --test-subject HEFMI-H01 \
  --cache-root data/processed/ahef_event_cache \
  --output-dir outputs/hefmi_healthy
```

Repeat the second command for the 17 participants in the task file. This retains
the original three model seeds, representation/class-weight sensitivities and
50 temporal mappings. Aggregate with:

```bash
python scripts/ahef/summarize_sensitivity_analyses.py \
  --input-dir outputs/hefmi_healthy --output-dir outputs/hefmi_healthy/summary
```

For FineMI and Shin 2017A, first list the folds and then run
[scripts/ahef/run_mechanism_controls.py](../scripts/ahef/run_mechanism_controls.py) once for each dataset and participant
pair in the task file:

```bash
python scripts/ahef/run_mechanism_controls.py \
  --datasets fine_mi shin_2017 \
  --write-task-file outputs/ahef_healthy_tasks.tsv
```

All preprocessing, feature stabilization, and classifier fitting occur within
the outer training fold. The held-out participant is used only for prediction
and metric calculation.

## 5. Run the multiscale TCN

Run `flat_multiscale_tcn` for seeds 2024, 2025, and 2026 with
[scripts/tcn/run_multiscale_tcn_loso.py](../scripts/tcn/run_multiscale_tcn_loso.py). The architecture, optimizer, and
selection rule are fixed in [configs/multiscale_tcn_protocol.json](../configs/multiscale_tcn_protocol.json) and
[configs/multiscale_tcn_baseline_protocol.json](../configs/multiscale_tcn_baseline_protocol.json). Each seed is scored
separately within every held-out participant. Participant-level metrics are
then averaged across the three seeds before paired cohort inference.

## 6. Aggregate results

The aggregation scripts are:

```text
scripts/manuscript/summarize_ahef_loso.py
scripts/ahef/summarize_mechanism_controls.py
scripts/manuscript/summarize_multiscale_tcn_baseline.py
scripts/manuscript/summarize_outer_training_prior.py
scripts/manuscript/generate_manuscript_tables.py
```

The last script rebuilds the participant-level evidence tables used by the
figure script. Statistical inference uses the held-out participant as the
independent unit. Event rows are not treated as independent replicates.
