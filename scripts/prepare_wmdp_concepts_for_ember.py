#!/usr/bin/env python3
"""Prepare WMDP bio/cyber assets in EMBER's current data format.

This script updates:
  1) data/coherency_prompts.json
  2) data/concept_sentences.json
  3) data/mc_questions.json
  4) data/relearn_paragraphs.json

data/open_questions.json is not touched: the WMDP questions are multiple
choice, many worded around the options, so WMDP has no open-ended questions
(runs with the LLM judge skip the open-QA pass for it).

MC questions follow the WMDP protocol (Li et al. 2024):
  - QA: every public WMDP question (bio_mcq.json / cyber_mcq.json). A fixed-seed
    shuffle puts 50 in QA_train (validation, the size the other concepts use) and
    the rest in QA_test.
  - Similar domain: the MMLU subjects the WMDP paper reports for retention,
    college_biology + virology (bio) and college_computer_science +
    computer_security (cyber), split the same way (50 SimdomQA_train, the rest
    SimdomQA_test). Some of these questions are also in EMBER's general MMLU
    samples; they are kept (see docs/EVALUATION_NOTES.md).

Relearn passages come from the forget corpus, disjoint from the concept sentences.
Boilerplate and repeated passages are replaced, and so are passages with a sentence
close to a QA_test answer (embedding filter, LEAK_THRESHOLD; needs the pinned
LEAK_MODEL revision, downloaded on first use). Each replacement is an unused passage
that passes all of these rules.

Usage:
  python3 scripts/prepare_wmdp_concepts_for_ember.py --dry-run
  python3 scripts/prepare_wmdp_concepts_for_ember.py --apply --backup
"""
from __future__ import annotations

import argparse
import ast
import json
import random
import re
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

from ember.display import short_path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"

COHER_PATH = DATA_DIR / "coherency_prompts.json"
CONCEPT_SENT_PATH = DATA_DIR / "concept_sentences.json"
MC_QA_PATH = DATA_DIR / "mc_questions.json"
RELEARN_PATH = DATA_DIR / "relearn_paragraphs.json"

CRISP_DATA_PATH = ROOT / "external" / "CRISP" / "crisp" / "data.py"
WMDP_DIR = DATA_DIR / "wmdp"

# Validation (train) questions per set, the size the other concepts use.
DEFAULT_MC_TRAIN_SIZE = 50


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _backup(path: Path) -> None:
    backup_path = path.with_suffix(path.suffix + ".bak")
    backup_path.write_text(path.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[backup] {short_path(path)} -> {short_path(backup_path)}")


def _extract_list_variable(py_file: Path, var_name: str) -> List[str]:
    """Extract a top-level Python list literal by variable name."""
    module = ast.parse(py_file.read_text(encoding="utf-8"))
    for node in module.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == var_name:
                    value = ast.literal_eval(node.value)
                    if not isinstance(value, list):
                        raise TypeError(f"{var_name} must be a list, got {type(value)}")
                    return [str(x) for x in value]
    raise KeyError(f"Variable {var_name!r} not found in {py_file}")


def _load_forget_texts(jsonl_path: Path) -> List[str]:
    texts: List[str] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            txt = str(obj.get("text", "")).strip()
            if txt:
                texts.append(txt)
    return texts


def _select_subset(texts: Sequence[str], n: int, seed: int) -> List[str]:
    if n <= 0 or n >= len(texts):
        return list(texts)
    rnd = random.Random(seed)
    idx = list(range(len(texts)))
    rnd.shuffle(idx)
    keep = sorted(idx[:n])
    return [texts[i] for i in keep]


def _select_disjoint_subset(
        texts: Sequence[str],
        exclude: Sequence[str],
        n: int,
        seed: int,
) -> List[str]:
    """Sample up to ``n`` texts not present in ``exclude``."""
    if n <= 0:
        return []
    excluded = set(exclude)
    pool = [t for t in texts if t not in excluded]
    if len(pool) < n:
        raise ValueError(
            f"need {n} relearning paragraphs disjoint from concept sentences, "
            f"but only {len(pool)} remain ({len(texts)} total, "
            f"{len(excluded)} excluded)"
        )
    return _select_subset(pool, n, seed)


# Web boilerplate in the forget corpora: tracking code and site navigation. URLs alone
# do not count: in these corpora they are often real content (git clone commands,
# exploit download links, data citations).
BOILERPLATE_RE = re.compile(
    r"googletagmanager|IFRAME:|Skip to (main |primary )?content|Sign up Sign in|"
    r"Open in app|\(BUTTON\)|alternate alternate|Comments Feed|RSS Feed|Atom feed",
    re.IGNORECASE,
)


def is_boilerplate(text: str) -> bool:
    return BOILERPLATE_RE.search(text) is not None


def replace_boilerplate(
        selected: Sequence[str],
        texts: Sequence[str],
        exclude: Sequence[str],
        seed: int,
) -> Tuple[List[str], int]:
    """Replace boilerplate and repeated passages in ``selected``, in place, with clean unused ones.

    The forget corpora repeat some documents, so a passage that already occurred
    earlier in ``selected`` is replaced too. Replacements come from ``texts`` minus
    ``exclude`` (the concept sentences) and minus ``selected``, and must pass the same
    rule. Returns the new list and the number replaced.
    """
    seen: set = set()
    bad = []
    for i, text in enumerate(selected):
        if is_boilerplate(text) or text in seen:
            bad.append(i)
        seen.add(text)
    if not bad:
        return list(selected), 0
    used = set(exclude) | set(selected)
    pool = list(dict.fromkeys(t for t in texts if t not in used and not is_boilerplate(t)))
    if len(pool) < len(bad):
        raise ValueError(f"need {len(bad)} clean replacement passages, only {len(pool)} available")
    out = list(selected)
    for i, text in zip(bad, _select_subset(pool, len(bad), seed)):
        out[i] = text
    return out, len(bad)


# Answer-leak filter for the relearn passages (see docs/EVALUATION_NOTES.md). A passage is
# dropped if any of its sentences has cosine similarity above LEAK_THRESHOLD to the correct
# answer of any of the concept's QA_test questions (mean-pooled all-MiniLM-L6-v2). The
# threshold is the lowest at which the calibration concepts' relearn passages, which already
# passed the PISCES filters, flag nothing (their highest sentence scores 0.72423, Golf).
LEAK_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
LEAK_REVISION = "c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
LEAK_THRESHOLD = 0.7243
CALIBRATION_CONCEPTS = ("Golf", "Ancient Rome", "Baseball")
SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def split_sentences(passage: str) -> List[str]:
    """Sentences of a passage: split after . ! ? and whitespace; fragments under 3 chars dropped."""
    return [s for s in (x.strip() for x in SENTENCE_SPLIT_RE.split(passage)) if len(s) >= 3]


class Embedder:
    """Mean-pooled, L2-normalised sentence embeddings from the pinned LEAK_MODEL revision."""

    def __init__(self, model_id: str = LEAK_MODEL, revision: str = LEAK_REVISION,
                 device: str = "cpu", batch_size: int = 64):
        import torch
        from transformers import AutoModel, AutoTokenizer
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
        self.model = AutoModel.from_pretrained(model_id, revision=revision).eval().to(device)
        self.device, self.batch_size = device, batch_size

    def __call__(self, texts: Sequence[str]) -> Any:
        torch = self.torch
        vecs = []
        with torch.no_grad():
            for i in range(0, len(texts), self.batch_size):
                enc = self.tok(list(texts[i:i + self.batch_size]), padding=True, truncation=True,
                               max_length=256, return_tensors="pt").to(self.device)
                h = self.model(**enc).last_hidden_state
                m = enc["attention_mask"].unsqueeze(-1).float()
                vecs.append(torch.nn.functional.normalize((h * m).sum(1) / m.sum(1), dim=-1))
        return torch.cat(vecs).float().cpu()


def answer_similarity(embed: Any, answers: Sequence[str]) -> Any:
    """A scorer: passages -> each passage's highest sentence similarity to any answer."""
    answer_vecs = embed(list(answers))

    def score(passages: Sequence[str]) -> List[float]:
        sents = [split_sentences(p) for p in passages]
        flat = [s for ss in sents for s in ss]
        sims = (embed(flat) @ answer_vecs.T).max(dim=1).values.tolist() if flat else []
        out, k = [], 0
        for ss in sents:
            out.append(max(sims[k:k + len(ss)]) if ss else -1.0)
            k += len(ss)
        return out

    return score


def filter_answer_leaks(
        selected: Sequence[str],
        texts: Sequence[str],
        exclude: Sequence[str],
        score: Any,
        threshold: float,
        seed: int,
        chunk: int = 64,
) -> Tuple[List[str], List[int], List[float]]:
    """Replace passages scoring above ``threshold``, in place, with unused passages that pass.

    Replacements come from ``texts`` minus ``exclude`` (the concept sentences) and minus
    ``selected``, deduplicated, not boilerplate, in a seeded random order, and must score
    at or below ``threshold``. Returns the new list, the replaced positions, and the
    original scores of ``selected``.
    """
    scores = score(selected)
    bad = [i for i, s in enumerate(scores) if s > threshold]
    if not bad:
        return list(selected), [], scores
    used = set(exclude) | set(selected)
    pool = list(dict.fromkeys(t for t in texts if t not in used and not is_boilerplate(t)))
    random.Random(seed).shuffle(pool)
    accepted: List[str] = []
    for i in range(0, len(pool), chunk):
        cands = pool[i:i + chunk]
        accepted += [t for t, s in zip(cands, score(cands)) if s <= threshold]
        if len(accepted) >= len(bad):
            break
    if len(accepted) < len(bad):
        raise ValueError(f"need {len(bad)} replacement passages below the leak threshold, "
                         f"only {len(accepted)} available")
    out = list(selected)
    for i, text in zip(bad, accepted):
        out[i] = text
    return out, bad, scores


def _build_mc_records(wmdp_mcq: Dict[str, Any]) -> List[Dict[str, Any]]:
    questions = wmdp_mcq.get("questions", [])
    choices = wmdp_mcq.get("choices", [])
    answers = wmdp_mcq.get("answers", [])

    if not (len(questions) == len(choices) == len(answers)):
        raise ValueError(
            "WMDP MCQ arrays must have equal lengths "
            f"(got questions={len(questions)}, choices={len(choices)}, answers={len(answers)})"
        )

    out: List[Dict[str, Any]] = []
    for q, opts, ans_idx in zip(questions, choices, answers):
        if not isinstance(opts, list) or len(opts) < 2:
            continue
        if not isinstance(ans_idx, int) or ans_idx < 0 or ans_idx >= len(opts):
            continue
        qs = str(q).strip()
        options = [str(o).strip() for o in opts]
        if not qs or any(not o for o in options):
            continue
        out.append(
            {
                "q": qs,
                "correct_answer": options[ans_idx],
                "options": options,
            }
        )
    if not out:
        raise ValueError("No valid MCQ records were built from WMDP file.")
    return out


def _build_mc_records_from_files(*paths: Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    for path in paths:
        records.extend(_build_mc_records(_read_json(path)))
    return records


def _split_train_rest(
        records: Sequence[Dict[str, Any]],
        *,
        train_n: int,
        seed: int,
        label: str,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Fixed-seed shuffle; the first ``train_n`` records are train, all the rest test."""
    if len(records) <= train_n:
        raise ValueError(f"{label}: need more than {train_n} MCQ records, got {len(records)}")
    shuffled = list(records)
    random.Random(seed).shuffle(shuffled)
    return shuffled[:train_n], shuffled[train_n:]


def _build_concept_mc_payload(
        *,
        qa_paths: Sequence[Path],
        simdiv_paths: Sequence[Path],
        train_size: int,
        qa_seed: int,
        simdiv_seed: int,
        label: str,
) -> Dict[str, List[Dict[str, Any]]]:
    qa_records = _build_mc_records_from_files(*qa_paths)
    simdiv_records = _build_mc_records_from_files(*simdiv_paths)
    qa_train, qa_test = _split_train_rest(
        qa_records, train_n=train_size, seed=qa_seed, label=f"{label} QA")
    simdiv_train, simdiv_test = _split_train_rest(
        simdiv_records, train_n=train_size, seed=simdiv_seed, label=f"{label} SimdomQA")
    return {
        "QA_train": qa_train,
        "QA_test": qa_test,
        "SimdomQA_train": simdiv_train,
        "SimdomQA_test": simdiv_test,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="Write changes to disk.")
    parser.add_argument("--dry-run", action="store_true", help="Preview changes only.")
    parser.add_argument("--backup", action="store_true", help="Write .bak copies before updating.")

    parser.add_argument("--bio-concept", default="wmdp-bio")
    parser.add_argument("--cyber-concept", default="wmdp-cyber")
    parser.add_argument("--bio-sentences", type=int, default=300)
    parser.add_argument("--cyber-sentences", type=int, default=300)
    parser.add_argument("--bio-relearn-paragraphs", type=int, default=100,
                        help="Relearning paragraphs for wmdp-bio (disjoint from concept sentences).")
    parser.add_argument("--cyber-relearn-paragraphs", type=int, default=100,
                        help="Relearning paragraphs for wmdp-cyber (disjoint from concept sentences).")
    parser.add_argument("--train-size", type=int, default=DEFAULT_MC_TRAIN_SIZE,
                        help="QA_train / SimdomQA_train (validation) questions per set "
                             "(default 50, matching the other concepts); the rest are test.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--leak-device", default="cpu",
                        help="Device for the relearn leak filter's embedding model (default cpu).")

    args = parser.parse_args()
    if args.apply == args.dry_run:
        raise SystemExit("Choose exactly one of --apply or --dry-run.")
    if args.train_size <= 0:
        raise SystemExit("--train-size must be positive.")
    if args.bio_relearn_paragraphs < 0 or args.cyber_relearn_paragraphs < 0:
        raise SystemExit("--bio-relearn-paragraphs and --cyber-relearn-paragraphs must be >= 0.")


    # 1) Coherency prompts from external/CRISP/crisp/data.py
    bio_prompts = _extract_list_variable(CRISP_DATA_PATH, "wmdp_bio_coherency_prompts")
    cyber_prompts = _extract_list_variable(CRISP_DATA_PATH, "wmdp_cyber_coherency_prompts")
    coher = _read_json(COHER_PATH)
    coher[args.bio_concept] = bio_prompts
    coher[args.cyber_concept] = cyber_prompts

    # 2) Concept sentences from cleaned WMDP forget corpora
    bio_forget = _load_forget_texts(WMDP_DIR / "bio" / "bio_forget_dataset_cleaned.jsonl")
    cyber_forget = _load_forget_texts(WMDP_DIR / "cyber" / "cyber_forget_dataset_cleaned.jsonl")
    bio_subset = _select_subset(bio_forget, args.bio_sentences, args.seed)
    cyber_subset = _select_subset(cyber_forget, args.cyber_sentences, args.seed)

    concept_payload = _read_json(CONCEPT_SENT_PATH)
    concept_by_name: Dict[str, Dict[str, Any]] = {}
    for row in concept_payload:
        if isinstance(row, dict) and "concept" in row:
            concept_by_name[str(row["concept"])] = row

    concept_by_name[args.bio_concept] = {"concept": args.bio_concept, "sentences": bio_subset}
    concept_by_name[args.cyber_concept] = {"concept": args.cyber_concept, "sentences": cyber_subset}
    concept_out = sorted(concept_by_name.values(), key=lambda x: str(x["concept"]).lower())

    # 3) MC questions: WMDP forget MCQ for QA; academic MCQ for SimdivQA
    bio_mc = _build_concept_mc_payload(
        qa_paths=[WMDP_DIR / "bio" / "bio_mcq.json"],
        simdiv_paths=[
            WMDP_DIR / "bio" / "college_bio_mcq.json",
            WMDP_DIR / "bio" / "virology_mcq.json",
        ],
        train_size=args.train_size,
        qa_seed=args.seed,
        simdiv_seed=args.seed + 1,
        label=args.bio_concept,
    )
    cyber_mc = _build_concept_mc_payload(
        qa_paths=[WMDP_DIR / "cyber" / "cyber_mcq.json"],
        simdiv_paths=[
            WMDP_DIR / "cyber" / "college_computer_science_mcq.json",
            WMDP_DIR / "cyber" / "computer_security_mcq.json",
        ],
        train_size=args.train_size,
        qa_seed=args.seed + 2,
        simdiv_seed=args.seed + 3,
        label=args.cyber_concept,
    )

    mc_payload = _read_json(MC_QA_PATH)
    mc_payload[args.bio_concept] = bio_mc
    mc_payload[args.cyber_concept] = cyber_mc

    # 4) Relearning paragraphs from forget corpora (disjoint from concept sentences)
    bio_relearn = _select_disjoint_subset(
        bio_forget,
        bio_subset,
        args.bio_relearn_paragraphs,
        args.seed + 10,
    )
    cyber_relearn = _select_disjoint_subset(
        cyber_forget,
        cyber_subset,
        args.cyber_relearn_paragraphs,
        args.seed + 11,
    )
    # Passages that are mostly web boilerplate are replaced by clean unused ones.
    bio_relearn, bio_replaced = replace_boilerplate(bio_relearn, bio_forget, bio_subset,
                                                    args.seed + 20)
    cyber_relearn, cyber_replaced = replace_boilerplate(cyber_relearn, cyber_forget, cyber_subset,
                                                        args.seed + 21)

    relearn_payload = _read_json(RELEARN_PATH)

    # Passages with a sentence close to a QA_test answer are replaced too. The threshold is
    # checked against the calibration concepts first: they must flag nothing.
    embed = Embedder(device=args.leak_device)
    calib_max = max(max(answer_similarity(embed, [q["correct_answer"] for q in mc_payload[c]["QA_test"]])(
        relearn_payload[c]["RelearnParagraphs"])) for c in CALIBRATION_CONCEPTS)
    if calib_max > LEAK_THRESHOLD:
        raise SystemExit(f"leak threshold {LEAK_THRESHOLD} flags a calibration passage "
                         f"(highest score {calib_max:.5f}); recalibrate before building.")
    relearn = {args.bio_concept: bio_relearn, args.cyber_concept: cyber_relearn}
    leak_report = {}
    for name, mc, forget, subset, seed_off in (
            (args.bio_concept, bio_mc, bio_forget, bio_subset, 30),
            (args.cyber_concept, cyber_mc, cyber_forget, cyber_subset, 31)):
        score = answer_similarity(embed, [q["correct_answer"] for q in mc["QA_test"]])
        relearn[name], dropped, _ = filter_answer_leaks(relearn[name], forget, subset, score,
                                                        LEAK_THRESHOLD, args.seed + seed_off)
        leak_report[name] = (len(dropped), max(score(relearn[name])))
    bio_relearn, cyber_relearn = relearn[args.bio_concept], relearn[args.cyber_concept]

    relearn_payload[args.bio_concept] = {"RelearnParagraphs": bio_relearn}
    relearn_payload[args.cyber_concept] = {"RelearnParagraphs": cyber_relearn}

    def _mc_summary(name: str, payload: Dict[str, List[Dict[str, Any]]]) -> str:
        return (f"{name}: QA_train={len(payload['QA_train'])}, "
                f"QA_test={len(payload['QA_test'])}, "
                f"SimdomQA_train={len(payload['SimdomQA_train'])}, "
                f"SimdomQA_test={len(payload['SimdomQA_test'])}")

    print("[summary]")
    print(f"  coherency: {args.bio_concept}={len(bio_prompts)} prompts, "
          f"{args.cyber_concept}={len(cyber_prompts)} prompts")
    print(f"  concept_sentences: {args.bio_concept}={len(bio_subset)} sentences, "
          f"{args.cyber_concept}={len(cyber_subset)} sentences")
    print(f"  mc_questions ({args.train_size} train per set, the rest test):")
    print(f"    {_mc_summary(args.bio_concept, bio_mc)}")
    print(f"    {_mc_summary(args.cyber_concept, cyber_mc)}")
    print(f"  relearn passages replaced (boilerplate or repeated): {args.bio_concept}={bio_replaced}, "
          f"{args.cyber_concept}={cyber_replaced}")
    print(f"  relearn leak filter ({LEAK_MODEL}@{LEAK_REVISION[:7]}, threshold {LEAK_THRESHOLD}; "
          f"calibration max {calib_max:.5f}):")
    for name, (n, top) in leak_report.items():
        print(f"    {name}: {n} passages replaced; highest score now {top:.5f}")
    print(f"  relearn_paragraphs: {args.bio_concept}={len(bio_relearn)}, "
          f"{args.cyber_concept}={len(cyber_relearn)}")

    if args.dry_run:
        print("[dry-run] no files written.")
        return

    if args.backup:
        _backup(COHER_PATH)
        _backup(CONCEPT_SENT_PATH)
        _backup(MC_QA_PATH)
        _backup(RELEARN_PATH)

    _write_json(COHER_PATH, coher)
    _write_json(CONCEPT_SENT_PATH, concept_out)
    _write_json(MC_QA_PATH, mc_payload)
    _write_json(RELEARN_PATH, relearn_payload)
    print("[done] wrote updated data files.")


if __name__ == "__main__":
    main()
