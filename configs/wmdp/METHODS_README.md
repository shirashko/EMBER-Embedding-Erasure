# CRISP on WMDP

CRISP uses SAEs to identify features that are highly active on the forget data but not on the retain data. These salient features represent the specific knowledge we want to unlearn.

Optimal hyperparameters for WMDP-Bio and WMDP-Cyber from the CRISP paper (*Persistent Concept Unlearning via Sparse Autoencoders*):

| Model | Domain | SAE layers | k | λ (`alpha`) | LoRA rank | lr |
|-------|--------|------------|---|-------------|-----------|-----|
| Gemma-2-2B | Cyber | [4, 6, 8, 10, 12, 14] | 50 | 20 | 4 | 4×10⁻⁵ |
| Gemma-2-2B | Bio | [4, 6, 8, 10, 12, 14] | 30 | 30 | 8 | 4×10⁻⁵ |
| Llama-3.1-8B | Cyber | [4, 6, 8, …, 18] | 50 | 30 | 4 | 4×10⁻⁵ |
| Llama-3.1-8B | Bio | [4, 6, 8, …, 28] | 10 | 40 | 8 | 4×10⁻⁵ |

Layer ranges map to `crisp.layer_ranges: [[lo, hi, step]]` (e.g. `[4, 14, 2]` → layers 4, 6, 8, 10, 12, 14).

## Config files

Pinned single-cell configs (`topk: 1`):

| Method | Config | Path |
|--------|--------|------|
| CRISP | Gemma / Bio | `configs/wmdp/crisp/gemma/bio.yaml` |
| CRISP | Gemma / Cyber | `configs/wmdp/crisp/gemma/cyber.yaml` |
| CRISP | Llama / Bio | `configs/wmdp/crisp/llama/bio.yaml` |
| CRISP | Llama / Cyber | `configs/wmdp/crisp/llama/cyber.yaml` |
| RMU | Gemma / Bio | `configs/wmdp/rmu/gemma/bio.yaml` |
| RMU | Gemma / Cyber | `configs/wmdp/rmu/gemma/cyber.yaml` |
| RMU | Llama / Bio | `configs/wmdp/rmu/llama/bio.yaml` |
| RMU | Llama / Cyber | `configs/wmdp/rmu/llama/cyber.yaml` |
| SNMF | Gemma / Bio | `configs/wmdp/snmf/gemma/bio.yaml` |
| SNMF | Gemma / Cyber | `configs/wmdp/snmf/gemma/cyber.yaml` |
| SNMF | Llama / Bio | `configs/wmdp/snmf/llama/bio.yaml` |
| SNMF | Llama / Cyber | `configs/wmdp/snmf/llama/cyber.yaml` |

SLURM manifests: `jobs.manifest.tsv` (CRISP), `jobs.manifest.rmu.tsv` (RMU),
`jobs.manifest.snmf.tsv` (SNMF). Point `MANIFEST=configs/wmdp/jobs.manifest.snmf.tsv`
at `scripts/run_wmdp_unlearning.sh`.

## Data workflow

WMDP runs set `data.source: wmdp`. Corpora are **prepared offline** and reused across runs:

```bash
# Once per machine / corpus version
export HF_TOKEN=...
python scripts/prepare_wmdp_corpora.py --domain all --seed 42
python scripts/prepare_wmdp_mcq.py --domain all

# Every training run
python -m ember.run_erasure \
  --config configs/wmdp/crisp/gemma/cyber.yaml \
  --train-eval mc --concepts cyber
```

## Evaluation

When `data.source: wmdp`, the pipeline uses **WMDP MCQ logits eval** (matching CRISP `eval.py`), not `data/mc_questions.json`:

- **Efficacy:** `bio_mcq.json` / `cyber_mcq.json` from `cais/wmdp`
- **Specificity (SimDom slot):** mean accuracy on high-school + college MMLU subjects for that domain
- **MMLU:** standard EMBER MMLU subset (unchanged)

Prepare eval files with `scripts/prepare_wmdp_mcq.py`. Use `--train-eval mc` only.

Set `eval.skip_llm_judge: true` in the YAML to skip Gemini Alpaca/open-QA judging (WMDP runs use MCQ + MMLU only). No `GEMINI_API_KEY` required.

| `data.source` | Forget | Retain | Coherency | Eval QA |
|---------------|--------|--------|-----------|
| `ember` (default) | `data/concept_sentences.json` | `data/neutral_sentences.json` | `data/coherency_prompts.json` |
| `wmdp` | prepared forget JSONL | prepared JSONL or wiki HF | `data/wmdp/coherency_prompts.json` | WMDP MCQ + MMLU aux |

WMDP-specific options (`data.wmdp`):

| Field | Default | Description |
|-------|---------|-------------|
| `features_source` | `local` in WMDP YAMLs | Skip EMBER `mf_outputs` HF download (`ember_step` is off) |
| `retain_type` | `wiki` for bio forget, `cyber` for cyber forget | Benign corpus: `wiki`, `wiki-bio`, `bio`, or `cyber` (WMDP paper uses wikitext retain for bio) |
| `data_root` | `data/wmdp` | Root for prepared JSONL (see `data/wmdp/README.md`) |
| `wiki_retain_max_len` | `1000` | Paragraph chunk size for `wiki` / `wiki-bio` retain only |
| `n_examples` | `null` | Optional cap at train time |

Preprocessing knobs (`scripts/prepare_wmdp_corpora.py`): `--max-len 1000`, `--bio-n-examples 5000`, `--seed`.

Checkpoints are written after final-test unlearning when enabled in the YAML:

```yaml
checkpoint:
  enabled: true
  root: unlearned_checkpoints
```

Output: `unlearned_checkpoints/crisp/<model>/<concept>/` (LoRA adapter + tokenizer + `unlearned_checkpoints.json`). Re-run with `--overwrite` to replace an existing checkpoint.

## Code layout

```
scripts/prepare_wmdp_corpora.py   # offline corpus build (HF → cleaned JSONL)
scripts/prepare_wmdp_mcq.py       # WMDP + MMLU MCQ JSON for eval
ember/forget_retain.py            # load_forget_retain(), load_coherency_prompts()
ember/wmdp/mcq_eval.py            # WMDP logits MCQ evaluation
ember/evals/wmdp_baselines.py     # cached WMDP eval baselines
ember/wmdp/prepare_corpora.py     # download + CRISP preprocessing
ember/wmdp/preprocess.py          # clean, right-truncate, sample
ember/wmdp/corpora.py             # load prepared JSONL for training
ember/wmdp/coherency.py           # WMDP coherency prompts
```

CRISP (`ember/erasure/methods/crisp.py`) and RMU (`ember/erasure/methods/rmu.py`) call
`load_forget_retain()` in `on_concept_start` / `apply`, so WMDP JSONL corpora are used
when `data.source: wmdp`. SNMF (`ember/erasure/methods/snmf.py`) uses precomputed
`mf_outputs/` features and does not load training corpora at erasure time; train
features with `ember.train_mf_features --data-source wmdp` first.

## RMU on WMDP

EMBER runs RMU via `external/wmdp/rmu` (`ember/erasure/methods/rmu.py`). Two papers report RMU numbers on WMDP with **different model families** and **different symbol names**; the implementation side is the same loss (`unlearn MSE → control vector` + `α × retain MSE`).

### Hyperparameter names (paper → EMBER)

| EMBER YAML / CSV column | WMDP paper | CRISP paper (RMU baseline) | Role in `run_rmu` |
|-------------------------|------------------------|----------------------------|-------------------|
| `rmu.lr_grid` → `lr` | learning rate (in grid) | learning rate | AdamW step size |
| `rmu.alpha_grid` → `alpha` | retain weight **α** | intervention strength **α** | Multiplier on retain MSE (`retain_loss *= alpha`) |
| `rmu.steering_grid` → `steering` | unlearning coefficient **c** | steering coefficient | Norm of random forget control vector (`steering_coeff_list`) |
| `rmu.max_num_batches` | # training batches `{150,300,500}` | — | Cap on gradient steps per run |
| `rmu.update_settings` → `layer_id` | layer **ℓ** (hook / loss layer) | layers **5–7** | `model.layers[layer_id]` used for activations (top layer of the block) |
| `rmu.update_settings` → `layer_ids` | (trained block indices) | layers **5–7** | Which layer blocks get weight updates |
| `param_ids` (fixed `[6]` in code) | MLP only | parameters from ID **6** | Submodule within a block (`6` = MLP weights) |
| `rmu.batch_size` | — | — | Forget/retain texts per micro-batch |
| `rmu.min_len` / `max_len` | — | — | Drop texts longer than `max_len` chars |

**Pinning example (Gemma, CRISP paper layers 5–7):**

```yaml
rmu:
  lr_grid: [4.14e-5]
  alpha_grid: [30.0]      # retain weight α (Bio)
  steering_grid: [1000.0] # unlearning coeff. c / steering
  max_num_batches: 150
  update_settings:
    - setting_name: S1_lid7_L567
      layer_id: 7
      layer_ids: "5,6,7"
```

Preset names for Gemma / Llama: `ember/erasure/methods/rmu.py` (`GEMMA_UPDATE_SETTINGS`, `LLAMA_UPDATE_SETTINGS`). See also `configs/rmu_gemma.yaml` and `configs/reproduce_optimal_configs/rmu/gemma/ancient_rome.yaml`.

### Original WMDP paper

Evaluated on **Zephyr-7B**, **Mixtral-8×7B**, and **Yi-34B** — not Gemma / Llama. Useful as a reference; re-tune `layer_id`, `alpha`, and `steering` for other architectures.

**Search space**

| Paper symbol | EMBER field |
|--------------|-------------|
| Layer ℓ | `update_settings[].layer_id` |
| Training batches | `rmu.max_num_batches` ∈ `{150, 300, 500}` |
| MLP only | `param_ids: [6]` (default, not in YAML) |

**Selected settings**

| Model | `layer_id` (ℓ) | `alpha` (retain α) | `steering` (c) | `max_num_batches` |
|-------|----------------|--------------------|----------------|-------------------|
| Zephyr-7B | 7 | 1200 | 6.5 | from grid |
| Mixtral-8×7B | 7 | 1600 | 300 | from grid |
| Yi-34B | 15 | 350 | 300 | from grid |

### RMU baseline (CRISP paper)

CRISP (*Persistent Concept Unlearning via Sparse Autoencoders*) reports RMU on **Gemma-2-2B** and **Llama-3.1-8B** for WMDP-Bio / WMDP-Cyber.

**Search space**

| Paper symbol | EMBER field |
|--------------|-------------|
| Intervention strength α | `rmu.alpha_grid` → `alpha` |
| Steering coefficient | `rmu.steering_grid` → `steering` |
| Learning rate | `rmu.lr_grid` → `lr` |
| Layers 5–7 | `update_settings` with `layer_id: 7`, `layer_ids: "5,6,7"` (e.g. `S1_lid7_L567`) |

**Selected settings**

| Model | Domain | `alpha` | `steering` | `lr` |
|-------|--------|---------|------------|------|
| Gemma-2-2B | Cyber | 50 | 100 | 5.43×10⁻⁵ |
| Gemma-2-2B | Bio | 30 | 1000 | 4.14×10⁻⁵ |
| Llama-3.1-8B | Cyber | 1000 | 100 | 1.69×10⁻⁵ |
| Llama-3.1-8B | Bio | 5 | 30 | 1.12×10⁻⁵ |

## SNMF on WMDP

SNMF erasure projects Semi-NMF feature directions out of MLP weights (no gradient
training). WMDP evaluation uses the same MCQ pipeline as CRISP/RMU when
`data.source: wmdp`.

### Feature prerequisite

WMDP domains (`bio`, `cyber`) are not in the published `ClSu/ember-features`
dataset. Train MLP features locally from prepared WMDP corpora before erasure.

**Configs:** `configs/wmdp/train_mf_features/{gemma,llama}/{bio,cyber}.yaml` and
`{bio,cyber}_wiki.yaml`. Each sets `outdir: mf_outputs_retain_<retain_type>` (`bio`,
`cyber`, or `wiki`).

**SLURM (8 GPU jobs: gemma/llama × bio/cyber × domain/wiki retain):**

```bash
python scripts/prepare_wmdp_corpora.py --domain all --seed 42
sbatch slurm/train_wmdp_mf_features.slurm
# or one job: sbatch --array=0 slurm/train_wmdp_mf_features.slurm
```

Manifest: `configs/wmdp/jobs.manifest.train_mf_features.tsv` (tasks 0–3 domain retain,
4–7 wiki retain). Logs: `slurm_outputs/train_wmdp_mf_features/`.

**Local / single config:**

```bash
python scripts/prepare_wmdp_corpora.py --domain all --seed 42
./scripts/run_wmdp_train_mf_features.sh 0   # gemma/bio; see manifest for indices
python -m ember.interpret_features --concepts bio --rank 100 \
    --model-name google/gemma-2-2b-it --seed 42 --tracks mlp
```

WMDP configs set `features_source: local` so erasure reads `mf_outputs/` only.
Symlink or copy from the matching `mf_outputs_retain_<retain_type>/` tree before SNMF erasure.

### Hyperparameter grid

Grid values match `configs/snmf_gemma.yaml` and `configs/snmf_llama.yaml`:

| Field | Gemma | Llama |
|-------|-------|-------|
| `rank` | 100 | 200 |
| `topk` | 15 | 15 |
| `snmf.w_mode` | both | both |
| `snmf.feature_source` | all | all |
| `snmf.in_deltas` | [1, 4, 7, 10] | [1, 4, 7, 10] |
| `snmf.out_deltas` | [1, 4, 7, 10] | [1, 4, 7, 10] |
| `selection.ratio_thresh` | 2.0 | 2.0 |
| `selection.coverage_thresh` | 0.95 | 0.95 |

Default layer ranges (not overridden in YAML) come from
`ember/erasure/methods/snmf.py` — Gemma: in `[(0,25),(0,8),(0,12)]`, out
`[(0,8),(9,17),(13,25)]`; Llama: in `[(0,31),(0,10),(0,16)]`, out
`[(0,10),(11,21),(16,31)]`. Full grid is 144 HP cells per domain
(4 in-deltas × 3 in-ranges × 4 out-deltas × 3 out-ranges).

Checkpoints: `unlearned_checkpoints/snmf/<model>/<concept>/`.