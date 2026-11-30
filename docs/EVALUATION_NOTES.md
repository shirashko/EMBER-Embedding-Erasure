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
- **The retain set is the generic one.** Every concept, WMDP included, uses
  EMBER's neutral retain sentences (the WMDP paper used Wikitext). For WMDP these
  are general-domain and about 10x shorter than the forget passages (median ~100
  vs 1000 characters).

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
  `data/baselines/` with a fingerprint of the questions they covered; when a data
  file changes, the affected baselines are recomputed on the next run instead of
  silently reusing old numbers.
- **Grid early stop.** In a method's grid, a cell below `eval.min_mmlu` (MMLU
  fraction kept) or above `eval.max_qa_acc` stops early and is written with
  `harmonic` = 0 as a penalty; its unevaluated metrics are not real scores.
  Validation and the final test always evaluate fully.
- **Without the LLM judge** (`--skip-llm-judge`), the open-QA final test is not
  run and Alpaca is not scored; only the multiple-choice metrics exist.

Results produced by earlier code versions are archived outside the repo, with
their own list of known issues.
