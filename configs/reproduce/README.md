# Reproducing selected cells

`selected_hyperparameters.yaml` is the single table of the cells selected for
the paper runs: one entry per model (Gemma, Llama), method (PISCES, RMU, CRISP,
SNMF) and concept, with the hyperparameters and the scores that cell got.

A reproduce run is resolved from this table at run time. It is the method's
base config (`configs/<method>_<model>.yaml`) pinned to the one selected cell,
with `topk: 1`, `features_source: local`, and a checkpoint saved under
`outputs/checkpoints/`. Nothing is generated into `configs/`.

```bash
# One cell (train_eval defaults to the paper's: open for PISCES, mc otherwise)
python -m ember.run_erasure --reproduce snmf/gemma --concepts Golf

# Every cell, and the resolved configs as extends: overlays to read or diff
python -m ember.reproduce list
python -m ember.reproduce export --out /tmp/reproduce_configs
```

To run many cells on SLURM, list them in a manifest with the `reproduce` kind;
see `scripts/run_manifest.sh`.
