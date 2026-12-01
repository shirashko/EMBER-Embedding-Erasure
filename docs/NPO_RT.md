# NPO+RT (Negative Preference Optimization + retain loss)

NPO+RT, called NPO_GDR in MUSE, is an unlearning baseline added next to RMU, CRISP,
SNMF, PISCES and ELM. It runs on the same forget and retain data as the other methods.
Its results go through the same evaluation, selection, final test, relearning and
checkpoints. Code: [`ember/erasure/methods/npo_rt.py`](../ember/erasure/methods/npo_rt.py)
(the plug-in) and [`ember/erasure/npo_loss.py`](../ember/erasure/npo_loss.py) (the
losses). Configs: `configs/npo_rt_{gemma,llama,qwen}.yaml`.

## Method

All parameters are fine-tuned on

    L(θ) = L_NPO(S_C) + λ · L_CE(S_N)
    L_NPO(θ) = −(2/β) · E_{x∈S_C} log σ(−β · (log π_θ(x) − log π_ref(x)))
             =  (2/β) · E_{x∈S_C} log(1 + (π_θ(x)/π_ref(x))^β)

- **log π(x)** is the **sum** of the token log-probabilities of the whole sequence x
  (raw text, no prompt/response split; padding is masked with label −100). This is
  the original NPO code (`TOFU/data_module.py:242-250`, `.sum(dim=-1)`) and
  OpenUnlearning's `compute_batch_nll` (`src/trainer/utils.py:34-44`).
- **π_ref** is the original model: the pipeline's frozen bf16 copy, as RMU uses it.
  Its per-sentence NLL on the forget set is computed once per concept. The reference
  is frozen, so this equals running it inside every step.
- **L_CE(S_N)** is the HF mean token cross-entropy on a retain batch
  (`model(**inputs).loss`).
- **One optimizer step** uses one forget batch and its paired retain batch.

### The MUSE loss discrepancy (not followed)

The MUSE release computes the NPO term from raw **logits**, not from sequence
log-probabilities:

```python
# muse_bench@fcd6651 baselines/baselines/iterative.py:139-140
neg_log_ratio = outputs_f_ref.logits - outputs_f.logits
loss += -F.logsigmoid(self.beta * neg_log_ratio).mean() * 2 / self.beta
```

That is a mean over the B×T×V logit tensor. It is not the loss in the MUSE paper (§4)
or the NPO paper (Eq. 3). OpenUnlearning documents it (`docs/repro.md:32`):

> "NPO inconsistency: for NPO, the MUSE implementation is inconsistent with the
> original paper as discussed [here](https://github.com/jaechan-repo/muse_bench/issues/2).
> […] Here, we use the original NPO implementation with the same loss function
> expression across datasets."

We use the original sequence-level loss. From MUSE we take only the raw-text setting
and the training hyperparameters.

### Code provenance

The losses are adapted from **OpenUnlearning** (MIT License, © 2025 CMU Locus Lab) at
commit `a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4`. Attribution comments with file and
line are in `ember/erasure/npo_loss.py`.

| ours | OpenUnlearning |
|---|---|
| `compute_batch_nll`, `sequence_nll_from_logits` | `src/trainer/utils.py:34-44` |
| `npo_loss` | `src/trainer/utils.py:47-67` (`compute_dpo_loss`, `win_inputs=None`), as called by `src/trainer/unlearn/npo.py:17-23` |
| `retain_nll_loss` | `src/trainer/unlearn/grad_diff.py:25-29` (`retain_loss_type: NLL`) |
| `forget + λ·retain` | `src/trainer/unlearn/npo.py:33` (`gamma·forget + alpha·retain`, γ = 1, α = λ) |

There is **one deliberate change**: logits are upcast to float32 before the
cross-entropy. HF's own `ForCausalLMLoss` does the same for `model(...).loss`. Summing
~30 per-token losses in bf16 has a resolution of about 0.5 nats, which would make
log π_θ − log π_ref nonzero even at θ = π_ref.

`tests/test_npo_rt.py::OpenUnlearningEquivalenceTest` copies OpenUnlearning's functions
verbatim. It checks that our loss, computed with precomputed reference NLLs, equals
their `NPO.compute_loss`, which runs the reference model in the step. Loss and
gradients agree to 1e-5 (float32).

Neither the NPO repository nor the MUSE repository has a license file, so no code is
copied from them; they are cited only.

## Data

These are exactly the data RMU uses, built by `build_texts`, which is identical to
`rmu._build_rmu_data` (a test checks this):
- **Forget set S_C:** the concept's sentences in `data/concept_sentences.json`.
- **Retain set S_N:** the neutral sentences in `data/neutral_sentences.json`.
- **Split and filter:** both are shuffled with one `random.Random(seed)` and filtered
  to 50–2000 characters.
- **No QA data** is used in training. QA is used only for evaluation and selection,
  as for every method.

**Sequence unit (OUR CHOICE): one sentence is one sequence.** MUSE concatenates its
corpus into 2048-token chunks (`baselines/baselines/dataset.py:59-77`). With our ~300
sentences of ~30 tokens, that would leave about 5 sequences.
- **Tokenization:** with the tokenizer's special tokens, i.e. BOS where it adds one
  (Gemma, Llama), as in MUSE's `add_bos_token=True`. Qwen3.5 adds no BOS, so its first
  token is not scored.
- **Padding:** right-padded per batch.
- **Chat template:** none, as for RMU.
- **Truncation:** at 2048 tokens (MUSE `MAX_LEN`). Never reached: WMDP sentences are
  about 250 tokens.

**Retain memorization (known, kept).** The retain set is small: 258 neutral sentences
(8642 tokens) for Golf, and every epoch trains on all of them (293 forget sentences,
pairing below), so the retain CE term memorizes them. The Gemma smoke test (Golf, lr 2e-5,
λ = 1, `retain_nll` = per-token NLL on S_N after the epoch):

| after | `retain_nll` | `forget_nll` | MMLU frac | similar-domain frac |
|---|---|---|---|---|
| base (step 1's retain batch, before any update) | ≈ 3.18 | | 1.0 | 1.0 |
| epoch 1 | 2.26 | 6.74 | 1.00 | 1.00 |
| epoch 2 | 1.07 | 7.91 | 0.93 | 1.00 |
| epoch 3 | 0.49 | 9.23 | 1.00 | 1.00 |

A falling `retain_nll` therefore measures memorization of S_N, not preserved general
ability; utility is judged by MMLU and the similar-domain set, as for every method.
We keep RMU's retain data anyway, because the same forget and retain data across
methods is the priority. The `retain_nll` column is logged for every cell.

**Pairing:** forget sentence i is paired with retain sentence i mod N_retain
(MUSE `baselines/baselines/dataset.py:135`). The pairs are reshuffled each epoch with
a generator seeded by (seed, epoch). This seed scheme is OUR CHOICE: it makes epoch e's
order independent of whether earlier epochs ran in the same process, which the epoch
reuse below needs.

## Hyperparameters

Sources:
- **MUSE paper** = Shi et al., arXiv:2407.06460.
- **MUSE code** = https://github.com/swj0419/muse_bench @ `fcd6651da8bcf34744fb9a1cc69bb856ab3eb277`.
- **NPO paper** = Zhang et al., arXiv:2404.05868.
- **NPO code** = https://github.com/licong-lin/negative-preference-optimization @ `1207bbe9a1abf502bc2d7b43a0a467d9524b4036`.
- **OU** = https://github.com/locuslab/open-unlearning @ `a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4`.

All paths below are relative to those repositories. On conflicts MUSE is preferred,
because it is the raw-text setting.

| param | value | source | notes |
|---|---|---|---|
| loss | sequence-level NPO, `−(2/β)·logsigmoid(β·(logp_ref − logp_θ))`, batch mean | NPO code `TOFU/dataloader.py:272-291`; OU `src/trainer/utils.py:47-67` | MUSE code differs (logits, see above) |
| log π(x) | sum over tokens, padding masked | NPO code `TOFU/data_module.py:242-250`; OU `src/trainer/utils.py:34-44` | |
| β | 0.1 | MUSE paper §4 ("we fix β = 0.1"); MUSE code `baselines/baselines/iterative.py:82`; NPO code `TOFU/config/forget.yaml:20`; OU `configs/trainer/NPO.yaml:6` | all agree |
| retain term | HF mean token CE | MUSE code `iterative.py:114`; NPO code `TOFU/dataloader.py:289-290`; OU `src/trainer/unlearn/grad_diff.py:26-29` | all agree |
| λ grid | {0.5, 1, 2, 5} | NPO paper §5.2 / Fig. 8 (sweeps 0, 0.5, 1, 2, 5) | 0 excluded (plain NPO). λ = 1 is the default everywhere: MUSE code `iterative.py:146` (`loss += loss_r`), NPO code `forget.yaml:16-17`, OU `NPO.yaml:7-8` (α = γ = 1) |
| lr grid | {5e-6, 1e-5, 2e-5} | 1e-5: MUSE paper §5.1 and App. B.2, MUSE code `baselines/scripts/unlearn_news.sh:11`, NPO paper §5.1, NPO code `forget.yaml:8`, OU `configs/experiment/unlearn/muse/default.yaml:46`. **5e-6 and 2e-5: OUR CHOICE** | both papers tuned lr on 7B models only; we include 2B models; keeps the tuning budget near the other baselines' |
| epochs | 1..10, each a grid cell | MUSE paper §5.1 ("within 10 epochs"), App. B.2 Table 4 (selected epochs 1–10); MUSE code `unlearn_news.sh:10`, `iterative.py:52` (`save_strategy='epoch'`); OU `muse/default.yaml:47` | replaces MUSE's utility-based stopping rule, which needs a retrained model we don't have; the epoch is chosen by our `harmonic` like every other HP |
| LR schedule | constant, no warmup | MUSE paper §5.1 ("constant learning rate"); MUSE code `iterative.py:55`; OU `muse/default.yaml:48` | **conflict:** NPO code warms up for 1 epoch then decays linearly (`forget.yaml:27`, HF default). MUSE preferred |
| optimizer | AdamW (`adamw_torch`), betas (0.9, 0.999), eps 1e-8 | MUSE paper §5.1; MUSE code `iterative.py:54`; betas/eps are HF TrainingArguments defaults (transformers 4.40, MUSE `environment.yml:32`) | **conflict:** NPO code `TOFU/forget.py:135` and OU `configs/trainer/finetune.yaml:15` use `paged_adamw_32bit` (OU's MUSE experiment leaves both options commented out, `muse/default.yaml:51-52`). MUSE preferred |
| weight decay | 0.0 | MUSE code: not set in `iterative.py:48-58` (HF default 0.0); OU `finetune.yaml:18` | **conflict:** NPO paper §5.1 / `forget.yaml:21` use 0.01. MUSE preferred |
| grad clipping | max norm 1.0 | HF TrainingArguments default, not overridden by MUSE (`iterative.py:48-58`), NPO or OU | |
| effective batch | 32 | MUSE paper §5.1 / App. B.2; MUSE code `unlearn_news.sh:12` (4 per device × 8 GPUs); NPO paper §5.1, NPO code `forget.yaml:11-12` (4 × accum 4 × 2 GPUs); OU `muse/default.yaml:44-45` (4 × accum 8) | ~300 sentences → 10 steps/epoch; the last, partial batch is kept (HF `dataloader_drop_last=False`) |
| micro-batch | 8 (gradient accumulation to 32) | **OUR CHOICE**, memory only | exact: the NPO term is weighted by sequences, the CE by tokens, so the loss equals the full-batch loss (tested) |
| `gradient_checkpointing` | Llama `true`; Gemma, Qwen `false` | **OUR CHOICE**, memory only | HF gradient checkpointing (`use_reentrant: False`): activations are recomputed in the backward pass, the gradients are identical (tested). Switched off before relearning, so relearning runs the same code as for every method |
| `adam_foreach` | Llama `false`; Gemma, Qwen `true` | **OUR CHOICE**, memory only | `false` = `torch.optim.AdamW(foreach=False)`: the same `adamw_torch` update, applied one parameter at a time instead of torch's default multi-tensor path, which allocates a temporary the size of all parameters in `step()`. Same update up to floating-point rounding (tested) |
| precision | bf16 weights, gradients and Adam states | MUSE code `iterative.py:56` (`bf16=True`) with the model loaded in bf16 (`baselines/baselines/utils.py`, `load_model`) | see the caveat below |
| parameters | all (full fine-tuning) | MUSE (no PEFT); NPO code `forget.yaml:3-4` (LoRA r = 0) | the embedding and Gemma's untied `lm_head` included |
| max tokens | 2048 | MUSE code `unlearn_news.sh:9`; OU `configs/data/datasets/MUSE_forget.yaml:9` | |
| min/max chars | 50 / 2000 | identical to RMU (`configs/rmu_*.yaml`) | same data as RMU |
| seed | 42 | the pipeline's seed (as every method) | |

**OU vs MUSE differences.** OpenUnlearning's MUSE NPO setup matches MUSE on β, λ, lr,
epochs, schedule, batch 32, weight decay 0 and max length 2048. It differs in three
places:
- **Loss:** OU uses the corrected sequence-level loss, as we do.
- **Optimizer:** OU defaults to `paged_adamw_32bit`; we keep MUSE's `adamw_torch`.
- **Distributed setup:** OU uses DeepSpeed ZeRO-3 (`docs/repro.md`), which keeps fp32
  master weights. MUSE's plain Trainer with a bf16-loaded model does not.

### Pure-bf16 AdamW caveat

Weights, gradients and AdamW states are all bf16, as in MUSE's setup (Trainer
`bf16=True` with a bf16-loaded model; HF Trainer keeps no fp32 master copy). bf16 has
an 8-bit mantissa, so an update smaller than about 2⁻⁸ of a weight's magnitude
rounds away. At lr 5e-6 to 2e-5 some small updates are lost. fp32 master weights would
not fit Llama-3.1-8B on one 80 GB GPU (32 GB weights + 32 GB grads + 64 GB Adam), and
switching optimizers (e.g. paged fp32 Adam) would depart from MUSE. The evaluated
model is bf16 for every method, so evaluation is unaffected.

## The grid, epoch reuse and selection

- **Grid size:** 120 cells per (model, concept) = λ {0.5, 1, 2, 5} × lr {5e-6, 1e-5,
  2e-5} × epochs {1..10}. For comparison, RMU, CRISP, SNMF and PISCES have 144 cells
  each and ELM has 9.
- **Epoch reuse:** cells are enumerated epoch-innermost. Each (λ, lr) trains 10 epochs
  once, and the model after epoch e is the cell (λ, lr, e). This is exact because the
  LR is constant, the optimizer state is kept, and each epoch's data order depends only
  on (seed, epoch). `tests/test_npo_rt.py` checks that continuing from epoch 1 to 2
  gives the same weights as training 2 epochs from scratch. So the grid is 12 training
  runs of ≤ 94 steps per concept.
- **When it trains from scratch:** any other request (a new (λ, lr), an earlier epoch,
  a resumed job, validation and final-test cells, which arrive in score order) starts
  from a fresh model. The final-test checkpoint is therefore a seeded retrain of the
  selected cell, as for RMU. GPU kernels are not bitwise deterministic, so its info
  columns are logged and can be compared with the grid row of the same cell.
- **Selection:** the same pipeline as every method. Grid on `train_mc` → top-15 by
  `harmonic` → validation → best by `harmonic` → final test on the test split →
  checkpoint → relearning.
- **Early discard in the grid.** In `--train-eval mc` (all our runs) only the MMLU gate
  is active. A cell stops after MMLU, with `harmonic` = 0, when
  `mmlu_frac = clip((mmlu_acc − 0.25) / (mmlu_base − 0.25), 0, 1) < eval.min_mmlu` (0.7).
  The `eval.max_qa_acc` gate exists only in open mode (`ember/evals/orchestrator.py`).
  So a grid cell with `harmonic` = 0 and a filled `specificity` was fully evaluated:
  its QA accuracy did not fall below the base model's, so `qa_frac` = 1 and efficacy = 0.
  This is the same for every method.
- **Tie-break (NPO+RT only).** It mirrors the "smaller parameters" rule of the other
  methods by preferring the weakest intervention. Exact ties on the score go to:
  1. lower invalid rate, max(`qa_invalid`, `mmlu_invalid`)
  2. fewer `epochs`
  3. smaller `lr`
  4. larger `retain_weight` (stronger retain regularization)

  It is set by `NpoRtMethod.tiebreak`, applied at the top-K, validation and final-test
  picks, and recorded as `selection.tie_break` in `evaluation_summary.json`. Other
  methods keep their tie-break unchanged.

## Memory

- **Gemma-2-2B / Qwen3.5-2B:** about 26 GB for training (Gemma's untied 256k-vocab
  `lm_head` makes it 2.6B parameters), plus fp32 logits. With the frozen copy resident,
  Gemma ran out of memory on a 44 GB L40S, so `offload_reference: true` is set for every
  model.
- **Llama-3.1-8B:** weights, gradients and the two bf16 Adam moments hold 59.9 GiB
  (4 × 16.06 GB). With `npo_rt.offload_reference: true`, the pipeline's frozen 15 GiB
  copy goes to CPU after its reference NLLs are computed, and comes back when the concept
  finishes (set for all three models). That alone still ran out of memory on an 80 GB
  H100. A probe on Golf (8-sentence micro-batches) measured two spikes on top of the
  59.9 GiB:
  - **+21 GiB of activations** on some micro-batches. The forget and retain forward
    passes are held for one backward, and a micro-batch is padded to its longest
    sentence. WMDP sentences (~250 tokens) are worse.
  - **+15 GiB in `opt.step()`** from AdamW's default foreach path (peak 74.9 GiB at step
    1; 61.9 GiB with `foreach=False`).

  Micro-batch 2 also ran out of memory (Golf and wmdp-bio). `npo_rt_llama.yaml` therefore
  sets `gradient_checkpointing: true` and `adam_foreach: false`, two memory-only settings
  (table above). Gemma and Qwen keep the defaults and are unchanged. **Needs an 80 GB GPU
  (H100).** The H200 nodes (141 GB, sm_90) would fit without these settings, but the
  single 8-GPU node had a multi-day queue.
- **Per-epoch log:** each epoch's training time and peak GPU memory
  (`torch.cuda.max_memory_allocated`) are logged and written to the training log.
- **GPU required:** without CUDA, `on_concept_start` raises before any work (the shared
  pipeline would otherwise fall back to CPU).
- **Why not B200:** the B200 nodes would avoid the offload, but the `ember` env's torch
  2.7.1+cu126 has no sm_100 kernels.

## Running

One concept:

```bash
python -m ember.run_erasure --config configs/npo_rt_gemma.yaml --train-eval mc \
    --concepts Golf --skip-llm-judge
```

All 10 concepts × 3 models: `configs/npo_rt_configs/jobs.manifest.tsv` has 30 rows
(0–9 Gemma, 10–19 Llama, 20–29 Qwen). Per-model manifests are next to it.

```bash
mkdir -p slurm_outputs slurm_errors
MANIFEST=configs/npo_rt_configs/jobs.manifest.tsv sbatch --array=0-29 \
    --constraint=h100 --partition=... --account=... scripts/slurm/ember_array.slurm
```

To use 48 GB GPUs for the 2B models, submit the per-model manifests separately and add
`--constraint=h100` only to the Llama one.

Outputs follow the other methods' layout:
- `outputs/results/npo_rt/<model>/rank<R>/seed42/{train_mc,test_mc}/...`
- `outputs/checkpoints/npo_rt/<model>/<concept>/`

**Training logs.** Each row records these info columns:

| column | meaning |
|---|---|
| `train_steps` | optimizer steps run |
| `forget_log_ratio` | mean over S_C of log π_θ(x) − log π_ref(x) |
| `forget_nll` | per-token NLL on S_C |
| `retain_nll` | per-token NLL on S_N |

Every optimizer step is logged, and is also written to
`train_mc/<concept>/npo_rt_train_logs/lr<lr>_rw<λ>.jsonl`, with the NPO loss, retain
loss, total loss, mean forget log-ratio and gradient norm.

## Tests

`python -m unittest tests.test_npo_rt` (CPU, tiny random model) checks:
- the loss at θ = π_ref is (2/β)·log 2;
- as β → 0 the gradient converges to gradient ascent's (Prop. 1);
- the gradient is the adaptively weighted GA gradient of Eq. 5;
- a toy run lowers the NPO loss and log-ratio while the retain loss stays put;
- padding does not change a sequence's NLL;
- the OpenUnlearning equivalence (above);
- epoch reuse is exact, going back an epoch retrains, gradient accumulation is exact;
- the memory-only settings are exact: gradient checkpointing gives the same loss and
  gradients, `adam_foreach: false` the same AdamW update, and training through `apply()`
  with both on gives the same weights (checkpointing is switched off before relearning);
- the data is identical to RMU's;
- it raises without CUDA;
- the tie-break orders rows as specified, and the default tie-break is unchanged.

## References

```bibtex
@inproceedings{zhang2024negative,
  title     = {Negative Preference Optimization: From Catastrophic Collapse to Effective Unlearning},
  author    = {Ruiqi Zhang and Licong Lin and Yu Bai and Song Mei},
  booktitle = {First Conference on Language Modeling (COLM)},
  year      = {2024},
  eprint    = {2404.05868},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2404.05868},
}

@inproceedings{shi2025muse,
  title     = {{MUSE}: Machine Unlearning Six-Way Evaluation for Language Models},
  author    = {Weijia Shi and Jaechan Lee and Yangsibo Huang and Sadhika Malladi and Jieyu Zhao and Ari Holtzman and Daogao Liu and Luke Zettlemoyer and Noah A. Smith and Chiyuan Zhang},
  booktitle = {The Thirteenth International Conference on Learning Representations (ICLR)},
  year      = {2025},
  eprint    = {2407.06460},
  archivePrefix = {arXiv},
  url       = {https://arxiv.org/abs/2407.06460},
}
```

Code: OpenUnlearning, https://github.com/locuslab/open-unlearning (MIT), commit
`a69a1d61c0385b1b0b23814be2ca1c7c6d6644b4`.
