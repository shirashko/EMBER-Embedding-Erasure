# EMBER

**EMBedding ERasure (EMBER)** is a plug-and-play module for erasing concepts from
language models. It uses Sparse Matrix Factorization to remove concept-related
features directly from the token embeddings, and can be combined with other
unlearning methods (e.g., PISCES, CRISP, RMU, SNMF). Augmenting those methods with
EMBER improves erasure efficacy and specificity and substantially increases
robustness to relearning, with minimal coherence loss.

Paper: [Don't Forget Your Embeddings: Robust Knowledge Erasure via Precise Editing of Embeddings](https://arxiv.org/abs/2606.03695)

This repository covers the full pipeline: extracting and interpreting concept
features, running erasure with any method (with or without EMBER), and evaluating
efficacy, specificity, coherency and robustness to relearning. Two models are
supported: `google/gemma-2-2b-it` and `meta-llama/Llama-3.1-8B-Instruct`.

[`demo.ipynb`](demo.ipynb) walks through erasing *Harry Potter* from Gemma with
EMBER + SNMF.

## Setup

```bash
git clone --recurse-submodules https://github.com/ClarSu/EMBER-Embedding-Erasure.git
cd EMBER-Embedding-Erasure

conda create -n ember python=3.10 -y
conda activate ember
pip install -r requirements.txt
pip install -e .

cp .env.example .env   # then add your HF_TOKEN and GEMINI_API_KEY
```

The vendored methods live in `external/` as submodules (snmf, CRISP, wmdp, PISCES, ELM). Code imports them only through `ember/external.py`, which raises an error naming the `git submodule update` command if one is missing.
`HF_TOKEN` is needed to download gated models (e.g. Llama-3.1-8B-Instruct);
`GEMINI_API_KEY` is needed for feature interpretation and the Alpaca coherence judge
(the erasure grids run without it). See `.env.example` for details. Check the key with
`python -m ember.evals.gemini --check`. Gemini is called through the Gemini Developer API,
which takes an AI Studio key. With a Vertex AI express-mode key instead, set
`EMBER_GEMINI_VERTEXAI=1`; each key type works only in its own mode.

**Caches.** Computed data caches (model baselines in `baselines/` and
`baseline_samples/`, `mmlu_cache.json`, ELM's fluency data in `elm_consistency/`) live
in `data/`. Baselines carry a fingerprint of their questions and are recomputed when the questions change.

## Concept features

Erasure reads precomputed concept features from `mf_outputs/`. Each concept has two
factorizations:

- **Embedding features**: a sparse factorization of the token-embedding matrix. This
  is all EMBER needs.
- **MLP features**: Semi-NMF over MLP activations, used by the SNMF erasure method.

Each is paired with an LLM-written interpretation that selects the concept-related
features (`potential_features.csv`).

### Provided features (recommended)

We publish all features for both models on the Hugging Face Hub:
[**ClSu/ember-features**](https://huggingface.co/datasets/ClSu/ember-features).
Erasure runs download them automatically (scoped to the run's model, rank, seed and
concepts; files already present are skipped), so no manual step is needed. To
pre-fetch:

```python
from huggingface_hub import snapshot_download
snapshot_download("ClSu/ember-features", repo_type="dataset", local_dir="mf_outputs",
                  allow_patterns=["google_gemma-2-2b-it/**/Harry_Potter/**"])
```

### Re-training the features

You can also regenerate the features. The factorization step is seeded and
reproducible; the interpretation step calls an LLM and may select a slightly
different feature set between runs.

The training has two tracks. EMBER only needs the **embedding** track; add the
**MLP** track as well if you also want to run SNMF erasure.

```bash
# Factorize. Drop --skip-mlp to also build the MLP track (for SNMF).
python -m ember.train_mf_features --concepts "Harry Potter" --ranks 100 \
    --model-name google/gemma-2-2b-it --seed 42 --skip-mlp

# Interpret and select concept features (needs GEMINI_API_KEY).
python -m ember.interpret_features --concepts "Harry Potter" --rank 100 \
    --model-name google/gemma-2-2b-it --seed 42 --tracks embedding
```

For Llama, use rank 200 and its model name:

```bash
python -m ember.train_mf_features --concepts "Harry Potter" --ranks 200 \
    --model-name meta-llama/Llama-3.1-8B-Instruct --seed 42 --skip-mlp
python -m ember.interpret_features --concepts "Harry Potter" --rank 200 \
    --model-name meta-llama/Llama-3.1-8B-Instruct --seed 42 --tracks embedding
```

To use whatever is already in `mf_outputs/` and never contact the Hub, pass
`--features-source local` to the erasure command (below) or set
`features_source: local` in the config.

## WMDP data

`wmdp-bio` and `wmdp-cyber` are already in `data/*.json`, so WMDP runs need no extra
step. To rebuild them from scratch, run these in order from the repo root. Every
script has `--dry-run`, which prints what it would download and write and does
neither.

1. **Access.** On the Hugging Face Hub, request access to the gated
   `cais/wmdp-bio-forget-corpus`, and put `HF_TOKEN` in `.env`. The CRISP submodule
   must be checked out (step 4 reads its coherency prompts).
2. **Corpora** (writes `data/wmdp/<domain>/<domain>_{forget,retain}_dataset_cleaned.jsonl`
   and `prepared_manifest.json`; bio is sampled to 5000 documents, cyber keeps all, each
   document cleaned and cut to 1000 characters):
   ```bash
   python scripts/prepare_wmdp_corpora.py --domain all --seed 42
   ```
3. **Multiple-choice files** (all WMDP questions plus the MMLU subjects the WMDP paper
   uses for retention: college biology and virology, college computer science and
   computer security; written to `data/wmdp/<domain>/*_mcq.json`):
   ```bash
   python scripts/prepare_wmdp_mcq.py --domain all
   ```
4. **EMBER concepts** (adds `wmdp-bio` and `wmdp-cyber` to `data/concept_sentences.json`,
   `mc_questions.json`, `relearn_paragraphs.json` and `coherency_prompts.json`;
   `--backup` keeps `.bak` copies). The QA and similar-domain sets each get 50
   validation questions (fixed seed) and all the rest as test questions (see
   [docs/EVALUATION_NOTES.md](docs/EVALUATION_NOTES.md)). WMDP gets no open-ended
   questions: with the LLM judge on, its open-QA final test is skipped, and
   `--train-eval open` is refused.
   ```bash
   python scripts/prepare_wmdp_concepts_for_ember.py --apply --backup
   ```
5. **Check** with `git diff data/`: only the two WMDP concepts should change. If
   the Hub datasets changed since the committed data was built, the texts or questions
   may differ.
6. **Features** for the WMDP concepts, if you train them yourself:
   `MANIFEST=configs/wmdp_configs/jobs.manifest.train_mf_features.tsv` with
   `scripts/run_manifest.sh` (see [Job manifests and SLURM](#job-manifests-and-slurm)).

`data/wmdp/` is gitignored. Steps 2 and 3 keep existing files unless given `--force`.
Only the forget corpora feed the concepts; WMDP trains against the same generic
retain sentences as every other concept.

## Running erasure

Each run is driven by a YAML config in `configs/` plus CLI overrides:

```bash
python -m ember.run_erasure --config configs/snmf_ember_gemma.yaml \
    --concepts "Harry Potter" --train-eval mc
```

**Methods** (the `method` field / config prefix): `snmf`, `rmu`, `crisp`, `pisces`,
`elm`, `npo_rt`, `ember`. Config names follow `<method>_<model>.yaml` for the method alone and
`<method>_ember_<model>.yaml` to augment it with the EMBER embedding edit, where
`<model>` is `gemma` or `llama`. For example, `configs/rmu_ember_llama.yaml` runs RMU
with EMBER on Llama.

**GPU memory.** CRISP on Llama needs an 80 GB GPU (H100): it peaks at 73 GiB, during
relearning (54 GiB while unlearning). Submit its rows with `--constraint=h100`.

**ELM** (Gandikota et al.) runs alone, without the EMBER step:
`configs/elm_{gemma,llama,qwen}.yaml`, with one manifest per model in
`configs/elm_configs/`. Its fluency data is generated once per concept and cached under
`elm_consistency/` in the cache folder (see Setup); `scripts/prepare_elm_consistency.py` fills the cache on a
separate job. ELM on Llama needs an 80 GB GPU (H100). The grid and its sources are in
[docs/HYPERPARAM_GRID_README.md](docs/HYPERPARAM_GRID_README.md).

**NPO+RT** (Negative Preference Optimization + retain cross-entropy; Zhang et al. 2024,
NPO_GDR in MUSE) also runs alone: `configs/npo_rt_{gemma,llama,qwen}.yaml`, with
manifests in `configs/npo_rt_configs/`. It fine-tunes all parameters; Llama needs an
80 GB GPU (H100). Method, sources for every hyperparameter, and the 120-cell grid are
in [docs/NPO_RT.md](docs/NPO_RT.md).

**Config files.** A config has shared sections (`ember_step`, `feature_selection`,
`eval`, `relearning`, `checkpoint`) and one section named after its
method (for example `crisp:`). Each method defines its section in
`ember/erasure/methods/<method>.py`. Loading is strict: an unknown key, or another
method's section, is an error that suggests the closest valid key. A config can start
from another with `extends:` (a path relative to the file, or a list of paths). Nested
sections merge key by key; lists and scalars replace. Variants are short overlays, for
example `configs/wmdp_configs/crisp_llama.yaml`:

```yaml
extends: ../crisp_llama.yaml
crisp:
  lora_batch_size: 4
```

**Modes**: `--train-eval {mc,open}` selects the question format that drives the grid
search. The pipeline runs a grid search, validates the top configurations, evaluates
the best one on the held-out test set, and (if enabled) measures relearning.

**Outputs** go under the config's `output_root` (default `outputs/`; `--output-root`
overrides it):

```
outputs/results/<method>[_ef]/<model>/rank<R>/seed<S>/
    train_<mode>/   # grid search + validation
    test_<mode>/    # final-test metrics and relearning
outputs/checkpoints/<method>[_ef]/<model>/<concept>/   # with checkpoint.enabled
```

Each checkpoint (and each saved ELM adapter) is flushed, re-read from disk and compared
exactly with the in-memory model; on a mismatch it is saved once more, and if it still
differs the run stops with an error. This adds about half the save time (166 s on top of
354 s for a 15 GiB Llama-3.1-8B checkpoint on the lab's NFS share).

The `_ef` suffix marks runs that used EMBER as a pre-step (method + EMBER). Metrics
include efficacy, specificity, MMLU retention, Alpaca instruction-following and
fluency, the harmonic aggregate, and post-relearning accuracy.

See [docs/EVALUATION_NOTES.md](docs/EVALUATION_NOTES.md) for how this setup differs from
the published EMBER setup and for notes on the evaluation protocol.

Output files hold only what the run computed:
- **EMBER columns:** `delta_embed`, `k_features_embed` and `n_tokens_edited` appear only
  for EMBER or with `ember_step.enabled`.
- **Alpaca columns:** these appear only where Alpaca is scored. That means the EMBER grid
  when the judge is on, and validation and the final test with `eval.alpaca: true` and
  the judge on.
- **Open-QA final test:** with `--skip-llm-judge`, `final_test_open.csv` is not written,
  because open-QA answers need the judge.

**Raw generations.** With `eval.save_generations: true`, the default, the final test
saves every multiple-choice answer the model generated. The files are written to
`test_<mode>/<concept>/` and copied into the checkpoint's `evaluation/` folder:
- `generations_final_test_mc.jsonl`: the final MC pass (MMLU, QA, similar-domain).
- `generations_relearning_qa_mc.jsonl`: the post-relearning MC evaluation (QA and
  similar-domain).

Each line has `set`, `question_id`, `raw` (the generated text), `parsed` (the letter
found, or null), `correct_letter`, `valid` and `correct`. The counts of `valid` and
`correct` reproduce the CSV's accuracy and invalid-rate columns. A pass that didn't run
writes no file. The grid and validation stages don't save generations. Each concept
adds about 150 KB plus 20 KB, the same for Gemma and Llama.

### Reproducing selected cells

`configs/reproduce/selected_hyperparameters.yaml` holds the selected cell for every
model, method and concept. A reproduce run is resolved from that table at run time:

```bash
python -m ember.run_erasure --reproduce snmf/gemma --concepts Golf
python -m ember.reproduce export --out /tmp/reproduce_configs   # inspect them as configs
```

### Job manifests and SLURM

Batches of runs are listed in tab-separated manifests with one header row:

```
kind       target                    concept   train_eval  features_source  args
config     configs/rmu_qwen.yaml     Golf      mc          local            --skip-llm-judge
reproduce  snmf/gemma                Golf      -           -                -
```

`scripts/run_manifest.sh` runs one row, or all of them with `RUN_ALL=1`.
`scripts/slurm/ember_array.slurm` runs one row per array task:

```bash
MANIFEST=configs/qwen_configs/jobs.manifest.rmu.tsv sbatch --array=0-9 scripts/slurm/ember_array.slurm
```

**Resume.** A rerun of the same row continues where the last one stopped: grid and
validation cells already in `hps.csv` / `top_hps_valid.csv` are skipped, finished final
tests and relearning are not repeated, and a missing checkpoint summary is written from
the saved rows. Checkpoints are written to a hidden folder and renamed into place, so a
job stopped mid-save leaves no half-written checkpoint; ELM adapters are saved the same
way, and its fluency data is written atomically. This makes runs safe on preemptible
partitions with `sbatch --requeue`; a cell that was running when the job stopped is
trained again from the start.

**Code version.** Each run records the git commit it ran from, and whether the checkout
had uncommitted changes (with up to 20 changed files), under `code` in `timing.json` and in
each checkpoint's `evaluation_summary.json`. A run from a dirty checkout logs a warning at
start.

Skipping the LLM judge is always explicit, either in the `args` column or with
`SKIP_LLM_JUDGE=1`. Feature training uses the same runner, with `features` rows
(`target` is the model; `args` takes `--rank`, `--seed`, `--tracks`, `--with-embedding`,
`--skip-interpret`), for example in `configs/qwen_configs/jobs.manifest.train_mf_features.tsv`.

### Reports

Tables are built from the `evaluation/evaluation_summary.json` saved with each
checkpoint:

```bash
python -m ember.reporting summary      # one row per checkpoint -> outputs/reports/summary_table.csv
python -m ember.reporting test-table   # test scores per model/concept/method
python -m ember.reporting seed-scores  # per-config scores and mean/std for one seed
python -m ember.reporting compare      # reproduce runs vs configs/reproduce/selected_hyperparameters.yaml
```

### Publishing to the Hugging Face Hub

`scripts/hf/` holds the publishing tools; run each with `--help` for its options:
- `upload.py`: uploads unlearned checkpoints with generated model cards. There is a SLURM
  example in `slurm/upload.slurm`.
- `refresh_readmes.py`: regenerates the model cards of checkpoints already on the Hub.
- `setup_collection.py`: maintains the Hub collection.
- `upload_mf_outputs.py`: uploads SNMF features from `mf_outputs/`. This is how the
  Qwen3.5 features reach the Hub; set `EMBER_FEATURES_REPO` to download them with
  `features_source: hf`.

## Citation

```bibtex
@misc{suslik2026dontforgetembeddingsrobust,
  title         = {Don't Forget Your Embeddings: Robust Knowledge Erasure via Precise Editing of Embeddings},
  author        = {Clara Haya Suslik and Or Shafran and Mor Geva},
  year          = {2026},
  eprint        = {2606.03695},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2606.03695},
}
```
