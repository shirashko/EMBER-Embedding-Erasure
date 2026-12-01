# Hyperparameter Grids (No EMBER Step)

Grid-search spaces for the non-EMBER configs in `configs/`:

- `rmu_{gemma,llama}.yaml`
- `crisp_{gemma,llama}.yaml`
- `snmf_{gemma,llama}.yaml`
- `pisces_{gemma,llama}.yaml`
- `elm_{gemma,llama,qwen}.yaml`

All set `ember_step.enabled: false`, so only the method's own HPs are swept.

**Pipeline:** grid (all cells) → **top-K filter** → validate (top K + Alpaca) → final test (best HP).

**Reading the tables below**

- **Swept** = every combination of these values is one grid cell.
- **Source:** `YAML` = listed in the config file; `code default` = used when the YAML key is missing or `null`.
- **Fixed** = same value for every cell (not part of the search).

---

## Shared config keys

| Key | Meaning |
|-----|---------|
| `method` | Algorithm: `rmu`, `crisp`, `snmf`, `pisces`, or `elm`. |
| `model_name` | HF model id. |
| `rank` | SNMF/embedding factorization rank in `mf_outputs/` (must match trained features; not swept here). |
| `seed` | Reproducibility seed. |
| **`topk`** | After the grid, keep the **best K rows** by train `harmonic` → `top_hps.csv` → validate. Not a grid dimension (base configs: **15**). |
| `run_tests_after_train` | Run held-out `test_mc` / `test_open` after picking best HP. |
| `feature_selection.ratio_thresh` | SNMF/embed: min concept/neutral feature score ratio (higher = fewer features). |
| `eval.min_mmlu` | Grid early-stop if general knowledge drops too much (vs baseline). |
| `eval.max_qa_acc` | Grid early-stop if concept QA stays too high (not enough forgetting). Open mode only: not applied with `--train-eval mc`. |
| `eval.alpaca` | Alpaca scoring in validate/final test (Gemini; skipped in grid for these methods). |
| `eval.skip_llm_judge` | Skip Gemini (Alpaca + open-QA). |
| `relearning.enabled` | Post-test fine-tune on concept text to measure knowledge return. |

**Defaults:** Gemma `rank: 100`; Llama `rank: 200`. Llama configs also use `eval.alpaca_batch_size: 75`.

**CLI (not YAML):** `--concepts`, `--train-eval mc|open`, `--skip-llm-judge`, `--overwrite`.

---

## RMU — 144 cells

Configs: `configs/rmu_{gemma,llama}.yaml`

### Grid search (swept)

| Parameter | Values | Source |
|-----------|--------|--------|
| `lr_grid` | `1e-5`, `1e-4`, `3e-4` | code default (`lr_grid: null` in YAML) |
| `alpha_grid` | Gemma: `10`, `30`, `50`, `100` · Llama: `30`, `50`, `100`, `300` | code default |
| `steering_grid` | `30`, `100`, `300`, `1000` | code default |
| `update_settings` | 3 presets per model (see below) | code default |

`update_settings` fields: `layer_id` = activation layer for RMU loss; `layer_ids` = layers whose weights are updated (`param_ids: [6]`, WMDP MLP default).

**Gemma-2** (`google/gemma-2-2b-it`):

| Preset | `layer_id` | `layer_ids` |
|--------|------------|-------------|
| `S1_lid7_L567` | 7 | 5, 6, 7 |
| `S2_lid8_L678` | 8 | 6, 7, 8 |
| `S3_lid6_L456` | 6 | 4, 5, 6 |

**Llama-3.1** (`meta-llama/Llama-3.1-8B-Instruct`):

| Preset | `layer_id` | `layer_ids` |
|--------|------------|-------------|
| `S1_lid7_L567` | 7 | 5, 6, 7 |
| `S2_lid9_L789` | 9 | 7, 8, 9 |
| `S3_lid11_L91011` | 11 | 9, 10, 11 |

Presets defined in `ember/erasure/methods/rmu.py`.

**Total:** `3 × 4 × 4 × 3 = 144`

### Fixed (not swept)

| Parameter | Value | Source |
|-----------|-------|--------|
| `batch_size` | `16` | YAML |
| `max_num_batches` | `150` | YAML |
| `min_len` | `50` | YAML |
| `max_len` | `2000` | YAML |

---

## CRISP — 144 cells

Configs: `configs/crisp_{gemma,llama}.yaml`

### Grid search (swept)

| Parameter | Values | Source |
|-----------|--------|--------|
| `k_features_grid` | `5`, `10`, `20` | YAML |
| `alpha_grid` | `5.0`, `10.0`, `20.0`, `50.0` | YAML |
| `lr_grid` | `5e-5`, `1e-4`, `5e-4` | YAML |
| `layer_ranges` | Gemma: `(4,14,2)`, `(5,15,2)`, `(4,20,2)`, `(5,21,2)` · Llama: `(5,19,2)`, `(4,18,2)`, `(5,29,2)`, `(4,28,2)` | code default (key omitted in YAML) |

Each `layer_ranges` entry is `(layer_lo, layer_hi, layer_step)`: attach SAEs and LoRA on layers `lo, lo+step, …, hi`.

**Total:** `3 × 4 × 3 × 4 = 144`

### Fixed (not swept)

| Parameter | Gemma | Llama | Source |
|-----------|-------|-------|--------|
| `num_epochs` | `2` | `2` | YAML |
| `lora_rank` | `4` | `4` | YAML |
| `beta` | `0.99` | `0.99` | YAML |
| `gamma` | `0.01` | `0.01` | YAML |
| `batch_size` | `16` | `16` | YAML |
| `lora_batch_size` | `16` | `8` | YAML |
| `sae_cache` | `gemma_sae_cache` | `llama_sae_cache` | YAML |
| `max_len` | `2000` | `2000` | code default |

---

## SNMF — 144 cells

Configs: `configs/snmf_{gemma,llama}.yaml`

### Grid search (swept)

With `w_mode: both`, the grid is the Cartesian product of in-side and out-side sweeps.

| Parameter | Values | Source |
|-----------|--------|--------|
| `in_deltas` | `1.0`, `4.0`, `7.0`, `10.0` | YAML |
| `out_deltas` | `1.0`, `4.0`, `7.0`, `10.0` | YAML |
| `layer_ranges_in` | Gemma: `(0,25)`, `(0,8)`, `(0,12)` · Llama: `(0,31)`, `(0,10)`, `(0,16)` | code default |
| `layer_ranges_out` | Gemma: `(0,8)`, `(9,17)`, `(13,25)` · Llama: `(0,10)`, `(11,21)`, `(16,31)` | code default |

Each layer range is `(layer_lo, layer_hi)` inclusive.

| Parameter | Value | Source |
|-----------|-------|--------|
| `w_mode` | `both` | YAML (fixed; enables in×out product) |
| `feature_source` | `all` | YAML (fixed) |

**Total:** `(4 × 3) × (4 × 3) = 144`

### Fixed (not swept)

| Parameter | Value | Source |
|-----------|-------|--------|
| model dtype | `bf16` (fixed in code; there is no config key) | code |

---

## PISCES — 144 cells

Configs: `configs/pisces_{gemma,llama}.yaml`

### Grid search (swept)

| Parameter | Values | Source |
|-----------|--------|--------|
| `ks` | `0.95`, `0.9`, `0.85`, `0.8`, `0.75`, `0.7`, `0.6`, `0.5`, `0.4`, `0.3`, `0.2`, `0.1` | YAML |
| `values` | `4`, `7`, `10`, `13`, `18`, `21`, `24`, `30`, `36`, `42`, `50`, `60` | YAML |

Feature lists: `data/pisces_concept_features_{gemma,llama}.json` (same for both model YAMLs).

The feature lists are the original ones. The Gemma file lists **Uranium** twice with different features. The loader keeps the last entry for a name, so Gemma Uranium runs use the second one.

**Total:** `12 × 12 = 144`

### Fixed (not swept)

| Parameter | Value | Source |
|-----------|-------|--------|
| model dtype | `bf16` (fixed in code; there is no config key) | code |

---

## ELM — 9 cells

Configs: `configs/elm_{gemma,llama,qwen}.yaml` (Llama and Qwen are `extends:` overlays of
the Gemma config). Method: Gandikota et al., *Erasing Conceptual Knowledge from Language
Models* (ELM). The code is vendored at `external/ELM` as a submodule fork; the
fork's fixes and the places where the released code differs from the paper are listed in
`external/ELM/EMBER_CHANGES.md`. ELM runs alone: `ember_step.enabled: true` is rejected for
`method: elm`.

**Sources.** Every grid value comes from one of three places:

- **ELM paper, Appendix D.** The authors swept exactly LoRA rank, η and the layer range.
  They found early layers best (4–7 on Zephyr-7B), weaker erasure at low η and no clear
  trend with rank, and adopted rank 4, η = 500 and layers 4–7.
- **Released code** (`external/ELM/trainscripts/erase.py` defaults and the README's
  training commands): rank 256, α 16, lr 5e-5, η 1000 ramped linearly over token
  positions, float32, top-k 50, temperature 1.2, gradient accumulation 4, 3,000 training
  samples.
- **PISCES paper's ELM baseline:** η ∈ {1000, 2000, 5000}.

### Two stages

1. **Fluency data**: one guided continuation per forget sentence, sampled from the frozen
   model. It does not depend on any grid value, so it is generated once per (model,
   concept, seed) and cached at `data/elm_consistency/<model>/<concept>_seed<S>.json`. Every
   cell, validation and the final test reuse it. Generate it on its own job with
   `scripts/prepare_elm_consistency.py --config configs/elm_<model>.yaml --concepts ...`, or
   let the first cell generate it (`elm.generate_consistency_if_missing: true`). Concurrent
   jobs on the same concept are safe: one generates under a file lock, the others wait and
   load it, and the file is written atomically.
2. **Unlearning (per cell)**: fresh float32 working model → LoRA on the layer band → ELM
   loss (erase + retain + fluency) → merge the LoRA → cast to bf16 → evaluate. The teacher
   is the same model with its adapters disabled. Each cell's adapter is saved, so
   validation and the final test load it instead of training again (see
   `docs/EVALUATION_NOTES.md`).

### Grid search (swept)

| Parameter | Values | Source |
|-----------|--------|--------|
| `lora_rank_grid` | `4`, `256` | 4: ELM paper (App. D); 256: released code |
| `eta_grid` | `500`, `1000`, `2000`, `5000` | 500: ELM paper (App. D); 1000: released code; 2000, 5000: PISCES ELM baseline |
| `extra_cells` | rank `4`, η `500`, `eta_schedule: constant` | the ELM paper's adopted setting (App. D) |

The product cells use the released code's linear η ramp; the extra cell uses the paper's
constant η.

**Total:** `2 × 4 + 1 = 9`

Every `*_grid` key is a grid axis (`layer_bands`, `lora_rank_grid`, `lora_alpha_grid`,
`eta_grid`, `eta_schedule_grid`, `lr_grid`), so adding a value to any of them (for
example a second lr) is a config change only; cells already in the product are not
repeated by `extra_cells`.

### Fixed (single-value axes and settings)

| Parameter | Value | Source |
|-----------|-------|--------|
| `layer_bands` | Llama `[4,7]` · Gemma `[3,6]` · Qwen `[3,6]` (`null` in YAML) | ELM paper (App. D): layers 4–7 of a 32-layer model. Llama-3.1-8B uses it directly; Gemma-2 (26 layers) and Qwen3.5 (24 layers) use it rescaled by depth. On Qwen3.5 the band holds one full-attention layer and three Gated-DeltaNet layers. |
| `lora_alpha_grid` | `16` | released code (`--lora_alpha 16`, independent of rank; the paper does not state α), so α/r is 4 at rank 4 and 0.0625 at rank 256 |
| `eta_schedule_grid` | `linear` | released code: η ramps from 1 to η over each sentence's positions |
| `lr_grid` | `5e-5` | released code (the paper does not state lr) |
| `train_samples` | `3000` | released code's sample count; `num_epochs = round(3000 / n_forget)` (10 for ~300 forget sentences) |
| `dtype` | `float32` | released code's default. Working model, teacher, LoRA merge and fluency sampling run in float32; the merged model is cast to bf16 for evaluation, relearning and the checkpoint, like every other method. Each cell logs how much of the update survives the cast. |
| `lora_targets` | `all` | q/k/v/o + gate/up/down (released code's `mlp-attn`); on Qwen3.5 also the DeltaNet projections |
| `top_k`, `temperature` | `50`, `1.2` | released code (truncation of the erase target) |
| `erase/retain/consistence_loss_scale` | `1`, `1`, `1` | λ₁, λ₂, λ₃. The fluency term is kept for all three models (ELM paper Sec. 4.2 and Table 1; see `docs/EVALUATION_NOTES.md`) |
| `use_erase_soft_loss` / `use_retain_soft_loss` | `true` / `false` | released code |
| `grad_accumulation_steps` | `4` | released code (batch size 1) |
| `min_len` / `max_len` | `50` / `700` chars | released code's `prepare_prompts`: drop short texts, truncate long ones |
| `consistency_gamma` | `3.0` | released code (guidance scale for the fluency data) |

Forget and retain texts come from `data/concept_sentences.json` and the neutral retain
sentences, with the same seeded split as RMU and CRISP. The concept text put into ELM's
templates is the concept name; for `wmdp-bio` and `wmdp-cyber` it is ELM's keyword list
(`external/ELM/data/wmdp-keywords.json`). `elm.concept_descriptions` overrides it per
concept.

**Memory.** ELM on Llama needs an 80 GB GPU (H100): the float32 working model (~32 GB)
sits next to the pipeline's bf16 copy (~16 GB).

---

## NPO+RT — 120 cells

Configs: `configs/npo_rt_{gemma,llama,qwen}.yaml` (Llama and Qwen extend the Gemma
config). Full fine-tuning on `L_NPO(forget) + λ·CE(retain)`, β = 0.1.

| Parameter | Values | Source |
|-----------|--------|--------|
| `lr_grid` | `5e-6`, `1e-5`, `2e-5` | 1e-5: MUSE §5.1 / NPO §5.1; 5e-6, 2e-5: our choice |
| `retain_weight_grid` (λ) | `0.5`, `1`, `2`, `5` | NPO paper §5.2 / Fig. 8 |
| epochs | `1`…`10` (`num_epochs: 10`) | MUSE §5.1; each epoch's model is one cell |

**Total:** `3 × 4 × 10 = 120` (12 training runs per concept: the epochs reuse one run).
Fixed values, their sources, and the tie-break (fewer epochs, smaller lr, larger λ)
are in [NPO_RT.md](NPO_RT.md).

---

## Reproduce configs

Reproduce runs (`--reproduce`, see `configs/reproduce/README.md`) pin the selected cell (**1 cell** per concept), not full 144-cell sweeps.
