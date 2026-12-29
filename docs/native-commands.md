# Native commands

[README](../README.md)

Run `python -B run.py prepare --out ../native` from the repository root, then change to `../native`. References to the root in the original commands below mean the restored directory. Training and external inputs are outside the default workflow.

### Environment and commands

Use a Git checkout for the release check. Run these commands from the repository root in a Python environment.

```bash
python -m pip install -r requirements.txt
python scripts/check_release.py
python scripts/reproduce.py tables --output-root outputs/reproduction
python scripts/reproduce.py figures --output-root outputs/reproduction
```

### Expected output

Tables are written to `outputs/reproduction/analysis_outputs/` and `outputs/reproduction/supplementary_analyses/`. PDF and PNG figures are written to `outputs/reproduction/figures/`.

For software tests and the original nested-weight runtime, also install PyTorch and pytest.

```bash
python -m pip install torch pytest
python -m pytest tests -q
python scripts/verify_nested_recovery.py
python scripts/reproduce.py nested --output-root outputs/reproduction
```

GPU requirements are in [environment/README.md](../configs/environment/README.md). Quick-start commands use saved outputs. Training from recordings is described in [FULL_REPRODUCTION.md](../docs/FULL_REPRODUCTION.md).

### Redraw the manuscript figures

Links open independent previews. The command checks the inventory, rescores available predictions, compares the regenerated tables and renders into a fresh folder. No training.

```bash
python run.py reproduce
```

