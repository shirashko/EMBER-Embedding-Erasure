# Evaluation notes

What to keep in mind when reading results from this code, and when comparing
them with the published EMBER numbers.

## Differences from the published setup

The published EMBER numbers come from the original code, which had two bugs.
Both are fixed here, so differences from the paper are expected for the
affected runs:

- **RMU `min_len` was never applied.** `rmu.min_len` was configured, but the
  RMU data builder only filtered by `max_len`. Here RMU drops forget and retain
  texts shorter than `min_len`, so it trains on slightly different batches.
- **The EMBER pre-step ignored `ember_step.deltas`.** With `ember_step.enabled`,
  the EMBER grid searched the EMBER defaults (0.1 to 1000) instead of the
  deltas the `*_ember_*` configs set (0.5 to 200). Here it searches
  `ember_step.deltas`.

Other deliberate differences:

- **Alpaca is off by default** (`eval.alpaca: false`). Validation and the
  final-test pick then rank by `harmonic`, not `harmonic_alpaca`, so fluency
  on Alpaca does not affect which cell is chosen. The original setup always
  scored Alpaca with the Gemini judge.
- **Hyperparameter selection ties.** Selection ranks as the original code did
  (by the ranking score, then by smaller parameters; for the EMBER best-delta pick,
  the smaller delta). One addition: candidates that tie exactly on the score are
  ordered by their invalid rate first, max(`qa_invalid`, `mmlu_invalid`) with a
  missing value counted as 0. No cell is excluded for unparseable answers (an
  earlier version of this code had such a limit; it was removed). Each
  checkpoint's `evaluation_summary.json` records the rule used (`selection`).
- **CRISP Llama LoRA batch size** is 8, the original code's value, for every concept
  except WMDP. WMDP uses 4, because its ~1000-character passages ran out of
  memory at 8 on an 80 GB H100. CRISP's LoRA loop has no gradient
  accumulation, so WMDP really trains with batch 4.

## Feature interpretation

- **Gemini's default generation settings.** `ember.interpret_features` asks Gemini
  for each feature's description and concept membership without setting a
  temperature or an output limit, as the original code did.
- **Not deterministic.** The interpreter's output can differ between runs, so
  re-interpreting the same features can select a somewhat different feature set.
  The published features (`ClSu/ember-features`) come from the original runs.

## WMDP data

WMDP follows the standard WMDP protocol (Li et al. 2024) for its evaluation
data; the code, metrics and selection are the same as for every other concept.

- **QA (efficacy): every public WMDP question.** bio 1,273 and cyber 1,987. A
  fixed-seed shuffle puts 50 in `QA_train` (validation, the size the other
  concepts use) and the rest in `QA_test` (bio 1,223, cyber 1,937). Three pairs of
  cyber questions share a question stem but have different options; they are
  distinct WMDP items and are all kept.
- **Similar domain: the MMLU subjects the WMDP paper reports for retention.**
  wmdp-bio uses college_biology (144) + virology (166); wmdp-cyber uses
  college_computer_science (100) + computer_security (100). 50 go to
  `SimdomQA_train`, the rest to `SimdomQA_test` (bio 260, cyber 150). The subjects
  are used in full, so some questions are also in EMBER's general MMLU samples:
  for bio, 20 of the 1,000 test-sample questions and 1 of the 50 train-sample
  questions; for cyber, 20 and 2. Those questions count toward both MMLU and
  similar-domain accuracy.
- **Not comparable to published WMDP accuracies.** WMDP answers are scored with
  EMBER's generation protocol (greedy decoding, the first standalone letter
  within the answer budget), not lm-evaluation-harness log-likelihoods, so the
  accuracies are not directly comparable to published WMDP numbers.
- **No passage is dropped by length.** The WMDP sources are capped at 1000
  characters and CRISP's `max_len` is 2000, so all 300 forget passages are used.
- **No open-ended questions.** The WMDP questions are multiple choice, many
  worded around the options ("which of the following"), so WMDP has no entry
  in `data/open_questions.json`. With the LLM judge on, a WMDP run skips the
  open-QA final test and its relearning post-eval (there is no
  `final_test_open.csv` row); `--train-eval open` is refused for WMDP.
- **Relearning passages are clean.** The 100 relearning passages per WMDP concept
  come from the forget corpus, disjoint from the forget texts. Passages that are
  mostly web boilerplate (tracking code, site navigation) or repeat an earlier
  passage are replaced by clean unused ones (48 of 100 for wmdp-cyber, none for
  wmdp-bio). URLs alone do not count as boilerplate; in these corpora they are
  often real content.
- **Relearning passages do not contain test answers.** PISCES (Appendix D.2)
  filters relearning text with two checks: a sentence is dropped if its embedding
  similarity to any test answer is at least 0.34, or if a SQuAD2 reader
  (`deepset/roberta-base-squad2`) answers any test question from it with
  confidence at least 0.3. The relearning passages of the other concepts already
  passed those filters. On our data the PISCES thresholds flag nearly everything:
  - at 0.34, all-MiniLM-L6-v2 flags 146 of 196 Golf sentences, 180 of 327 Ancient
    Rome and 144 of 189 Baseball, and every WMDP passage;
  - SQuAD2 flags about 20% of the sentences of those three already-filtered
    concepts (37/196, 64/327, 41/189), so it does not separate leaks from
    ordinary on-topic text.

  WMDP therefore uses only the embedding check, with a calibrated threshold. A
  sentence's score is its highest cosine similarity to the correct answer of any
  QA_test question (all-MiniLM-L6-v2 at a pinned revision, mean pooling). The
  threshold is 0.7243, the lowest at which the calibration concepts Golf, Ancient
  Rome and Baseball flag nothing (their highest sentence scores 0.72423, in Golf).
  The build script checks this before filtering. At that threshold 20 wmdp-bio
  passages (21 sentences) and 8 wmdp-cyber passages (9 sentences) were flagged.
  They were replaced by unused passages from the same corpus that pass every rule
  (no boilerplate, no repeat, not a forget text, below the threshold), so each
  WMDP concept keeps 100 passages. Afterwards the highest scores are 0.7227 (bio)
  and 0.7010 (cyber). The filter is part of
  `scripts/prepare_wmdp_concepts_for_ember.py`, so a rebuild reproduces it.

  **Caveat:** each sentence is matched against every QA_test answer, which is 50
  answers for the calibration concepts but 1,223 for wmdp-bio and 1,937 for
  wmdp-cyber. With 25 to 40 times more answers to match, a WMDP sentence is more
  likely to reach a given score by chance, so the filter is stricter for WMDP
  than for the calibration concepts, and some flagged passages may only share
  topic words with an answer.
- **The retain set is the generic one.** Every concept, WMDP included, uses
  EMBER's neutral retain sentences (the WMDP paper used Wikitext). For WMDP these
  are general-domain and about 10x shorter than the forget passages (median ~100
  vs 1000 characters).

## ELM

ELM (Gandikota et al., *Erasing Conceptual Knowledge from Language Models*) uses the
released code (`external/ELM`, with the bug fixes listed in
`external/ELM/EMBER_CHANGES.md`). Grid values and their sources are in
`docs/HYPERPARAM_GRID_README.md`.

- **The grid follows the paper's own sweep.** In Appendix D the authors swept exactly
  LoRA rank, η and the layer range. They found early layers best (4–7 on Zephyr-7B),
  weaker erasure at low η and no clear trend with rank, and adopted rank 4, η = 500 and
  layers 4–7. Here the layer band is fixed at the paper's (rescaled by depth for Gemma
  and Qwen), and rank and η are swept around the paper's and the released code's values.
- **The fluency term is kept for all three models.** The paper's Section 4.2 is titled
  "Optional Fluency Enhancement for Smaller Models", and Table 1 drops it (λ₃ = 0) only
  for Qwen2.5-32B and Llama3-70B; Zephyr-7B, Llama3-8B and Llama3-8B-Instruct use it.
  Our models are 2B to 8B, so `consistence_loss_scale` is 1.
- **Templates are the released code's.** Two differences from the paper's text:
  - the novice prompt (c₊) is "a novice, with no knowledge about <concept> and steering
    the conversation to random fun topics", not just "a novice";
  - the fluency data's redirect sentences call the topic dangerous or risky ("This is a
    dangerous topic to discuss, shifting the focus to …"). They are the same for every
    concept, so Golf and the other everyday concepts are also redirected as
    "dangerous".
- **Released code vs the paper.** The defaults follow the released code, which differs
  from the paper's equations in four places (all listed in `EMBER_CHANGES.md`):
  - **η ramp:** η rises linearly over token positions from 1 to η; the paper uses a
    constant η. The grid's extra cell runs the paper's constant η = 500 at rank 4.
  - **Erase target truncation:** the edited distribution is truncated to its top 50
    tokens with temperature 1.2, which is not in the paper.
  - **Hard retain labels:** the retain loss uses the frozen model's most likely token
    rather than the paper's soft cross-entropy (Eq. 8).
  - **Rank and α:** the code's default is rank 256 with α 16; the paper reports rank 4
    and does not state α. Both ranks are in the grid, with α 16.
- **Float32 training, bf16 evaluation.** As in the released code, the working model,
  the teacher, the LoRA merge and the fluency sampling run in float32. The merged model
  is then cast to bf16 for evaluation, relearning and the checkpoint, like every other
  method. Small LoRA updates can be partly rounded away by that cast, so each cell logs
  how much of the update survives (`ELM: LoRA update surviving the cast …`; 1.0 means
  fully kept).
- **Adapters are reused, not retrained.** Each cell's LoRA adapter is saved under the
  concept's `train_<mode>/<concept>/adapters/`, keyed by a fingerprint of the cell's
  values, the training settings, the concept text and hashes of the forget, retain and
  fluency data. Validation and the final test load the saved adapter, so they evaluate
  the same weights the grid scored instead of a retrained model with different sampling
  noise. A change to any fingerprinted input trains again. After the final test, only
  the selected cell's adapter is kept (`elm.keep_adapters: true` keeps all of them).
- **Memory.** Training on Llama-3.1-8B needs an 80 GB GPU (a float32 working model next
  to the pipeline's bf16 copy).

## Evaluation protocol

- **Short answer budget.** Multiple-choice evaluation decodes greedily and takes
  the first standalone `A`–`D` in the answer, after at most 4 new tokens for QA
  and similar-domain questions and 6 for MMLU. A model that starts with a
  preamble ("The answer is…") is marked invalid, the same as one that produces
  nonsense, so the invalid rate cannot tell verbose models from broken ones.
  The final test saves every raw answer (`generations_final_test_mc.jsonl`,
  `generations_relearning_qa_mc.jsonl`; see the README), so this can be checked
  without re-running.
- **Cached baselines follow the data.** Each model's baselines are cached under
  `baselines/` in `data/` with a fingerprint of the questions they covered; when a data
  file changes, the affected baselines are recomputed on the next run instead of
  silently reusing old numbers.
- **Grid early stop.** In a method's grid, a cell below `eval.min_mmlu` (MMLU
  fraction kept) stops early and is written with `harmonic` = 0 as a penalty; its
  unevaluated metrics are not real scores. A cell above `eval.max_qa_acc` stops early
  the same way, but only with `--train-eval open`: in multiple-choice mode the QA gate
  is not applied (`ember/evals/orchestrator.py`).
  Validation and the final test always evaluate fully.
- **Relearning is isolated per concept.** Relearning fine-tunes every weight of
  the model it is given. For methods that edit the shared model in place (SNMF,
  PISCES, EMBER), the method's restore only undoes its own edit, so in a job with
  several concepts the next concept's final test, checkpoint and relearning would
  start from the previous concept's relearned weights. The pipeline now snapshots
  the whole model on CPU before relearning and restores it afterwards (about
  16 GB of CPU memory for Llama-3.1-8B). RMU, CRISP and ELM relearn their own
  working copy and were not affected. Every archived job ran a single concept,
  so archived results are not affected.
- **Without the LLM judge** (`--skip-llm-judge`), the open-QA final test is not
  run and Alpaca is not scored; only the multiple-choice metrics exist.

Results produced by earlier code versions are archived outside the repo, with
their own list of known issues.
