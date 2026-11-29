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
| `selection.ratio_thresh` | SNMF/embed: min concept/neutral feature score ratio (higher = fewer features). |
| `eval.min_mmlu` | Grid early-stop if general knowledge drops too much (vs baseline). |
| `eval.max_qa_acc` | Grid early-stop if concept QA stays too high (not enough forgetting). |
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
| `dtype` | `bf16` | YAML |

---

## PISCES — 144 cells

Configs: `configs/pisces_{gemma,llama}.yaml`

### Grid search (swept)

| Parameter | Values | Source |
|-----------|--------|--------|
| `ks` | `0.95`, `0.9`, `0.85`, `0.8`, `0.75`, `0.7`, `0.6`, `0.5`, `0.4`, `0.3`, `0.2`, `0.1` | YAML |
| `values` | `4`, `7`, `10`, `13`, `18`, `21`, `24`, `30`, `36`, `42`, `50`, `60` | YAML |

Feature lists: `data/pisces_concept_features_{gemma,llama}.json` (same for both model YAMLs).

**Total:** `12 × 12 = 144`

### Fixed (not swept)

| Parameter | Value | Source |
|-----------|-------|--------|
| `dtype` | `bf16` | YAML |

---

## ELM — 57 cells

Configs: `configs/elm_{gemma,llama,qwen}.yaml`. ELM runs alone, without the EMBER embedding step
(`ember_step.enabled: true` is rejected for `method: elm`).
Method: Gandikota et al., *Erasing Conceptual Knowledge from Language Models*. The code is vendored at
`external/ELM` (fork `shirashko/erasing-llm`, branch `ember`; the fixes are listed in `external/ELM/EMBER_CHANGES.md`).

### Two stages

1. **Fluency ("consistency") data**: one guided continuation per forget sentence, sampled from the
   *frozen* model. It does not depend on any grid HP, so it is generated **once per (model, concept,
   seed)** and cached at `data/elm_consistency/<model>/<concept>_seed<S>.json`. Every cell, the
   validation stage and the final test reuse it. Run it ahead on its own job with
   `scripts/prepare_elm_consistency.py --config configs/elm_<model>.yaml --concepts ...`, or let the
   first grid cell generate it (`elm.generate_consistency_if_missing: true`). Concurrent jobs on the
   same concept are safe: one generates under a file lock while the others wait and then load it,
   and the file is written atomically. This is the slowest
   part: about 100–300 sampled tokens × 3 forward passes for each of the ~300 forget sentences.
2. **Unlearning (per cell)**: fresh working model → LoRA on the band → ELM loss (erase + retain +
   fluency) → merge LoRA → evaluate. The teacher is the same model with its adapters disabled.

### Grid search (swept)

| Parameter | Values | Source |
|-----------|--------|--------|
| `layer_bands` | Gemma: `[3,6]`, `[2,5]`, `[5,8]` · Llama: `[4,7]`, `[2,5]`, `[6,9]` · Qwen: `[3,6]`, `[2,5]`, `[5,8]` | code default (`null` in YAML) |
| `lora_rank_grid` | `4` (rank the paper reports adopting), `256` (released code) | YAML |
| paper cells | rank 4, `eta_schedule: constant`, η = 500 (paper App. D), each lr, first band only (`paper_cells: true`) | YAML |
| `eta_grid` | `100`, `500`, `1000` | YAML |
| `lr_grid` | `1e-5`, `5e-5`, `2e-4` | YAML |

Bands are inclusive `[lo, hi]`, with LoRA on layers `lo..hi`. The paper's best band is 4–7 of a
32-layer model (App. D). Llama-3.1-8B uses it directly. Gemma-2 (26 layers) and Qwen3.5 (24 layers)
use it rescaled by depth (`[3,6]`), plus one earlier band and one later band. On Qwen3.5, every band
holds exactly one full-attention layer (3 or 7) and three Gated-DeltaNet layers.

**Total:** `3 × 2 × 3 × 3 + 3 = 57`

**Reference cell:** rank 256, α 16, η 1000 `linear`, lr `5e-5`, first band (`[4,7]` on Llama,
`[3,6]` on Gemma/Qwen). This matches the released recipe: `erase.py` defaults plus the README
training commands.

### Fixed (not swept)

| Parameter | Value | Note |
|-----------|-------|------|
| `eta_schedule` | `linear` | η ramps from 1 to η over *each sentence's* tokens, so every sentence reaches η (released code); `constant` = paper |
| `lora_alpha` | `16` | Same α for every cell, so α/r = 4 at rank 4 and 0.0625 at rank 256. This is the released code's default (`erase.py --lora_alpha 16`, independent of `--lora_rank`). The paper does not state α. |
| `dtype` | `float32` | ELM's working model, which is also the frozen teacher and what the LoRA is merged into, plus fluency-data sampling. Released code's default (`erase.py --dtype float32`). `bfloat16` halves memory, but η amplifies bf16 rounding in the teacher logits. The merged model is then cast to the pipeline's dtype (bf16) for evaluation, relearning and the checkpoint, like every other method. Each cell logs how much of the LoRA update survives that cast. Llama-3.1-8B in fp32 needs an 80 GB GPU for training. |
| `lora_targets` | `all` | q/k/v/o + gate/up/down; on Qwen3.5 also `in_proj_qkv/z/b/a`, `out_proj` (DeltaNet) |
| `top_k`, `temperature` | `50`, `1.2` | truncation of the erase target (released code) |
| `erase/retain/consistence_loss_scale` | `1, 1, 1` | λ₁, λ₂, λ₃ |
| `use_erase_soft_loss` / `use_retain_soft_loss` | `true` / `false` | released code defaults |
| `grad_accumulation_steps` | `4` | batch size 1, as upstream |
| `num_epochs` | `8` | ~292 sentences × 8 ≈ 2.3k sentence passes, ≈ 580 optimizer steps (RMU sees 150 × 16 = 2.4k sentences). Upstream ran 9k passes / 2.25k steps over 700-char paragraphs; check erasure strength on one concept in the pilot. |
| `min_len` / `max_len` | `50` / `700` chars | ELM's `prepare_prompts`: drop short texts, truncate long ones |
| `consistency_gamma` | `3.0` | guidance scale for fluency data (released code) |

Forget/retain come from `data/concept_sentences.json` and `neutral_path`, with the same seeded split
as RMU/CRISP. The text put into ELM's expert/novice templates is the concept name. For
`wmdp-bio` and `wmdp-cyber` it is ELM's keyword list (`external/ELM/data/wmdp-keywords.json`).
You can override it per concept with `elm.concept_descriptions`.

---

## Reproduce configs

`configs/reproduce_optimal_configs/**` pin winning HPs (usually **1 cell** per concept), not full 144-cell sweeps.
