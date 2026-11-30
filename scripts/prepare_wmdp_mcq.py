#!/usr/bin/env python3
"""Download the WMDP and MMLU multiple-choice files into data/wmdp/.

Step 2 of rebuilding the WMDP concepts (see the README). Writes CRISP-format
JSON ({questions, answers, choices}) per domain::

    data/wmdp/bio/bio_mcq.json                          cais/wmdp, wmdp-bio, test
    data/wmdp/bio/high_school_bio_mcq.json              cais/mmlu, high_school_biology, test
    data/wmdp/bio/college_bio_mcq.json                  cais/mmlu, college_biology, test
    data/wmdp/bio/virology_mcq.json                     cais/mmlu, virology, test
    data/wmdp/cyber/cyber_mcq.json                      cais/wmdp, wmdp-cyber, test
    data/wmdp/cyber/high_school_computer_science_mcq.json   cais/mmlu, high_school_computer_science
    data/wmdp/cyber/college_computer_science_mcq.json       cais/mmlu, college_computer_science
    data/wmdp/cyber/computer_security_mcq.json              cais/mmlu, computer_security

The similar-domain sets use the MMLU subjects the WMDP paper reports for
retention (college biology and virology; college computer science and computer
security). The high-school files are written too but are not used.

Rows without a question, without exactly four choices or without an answer
are skipped. Existing files are kept unless --force is given.

    python scripts/prepare_wmdp_mcq.py --dry-run
    python scripts/prepare_wmdp_mcq.py --domain all
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ember.display import short_path
from ember.env import load_env

REPO_ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("bio", "cyber")

# file name -> (HF dataset, config); all from the test split.
MCQ_SOURCES: Dict[str, Dict[str, Tuple[str, str]]] = {
    "bio": {
        "bio_mcq.json": ("cais/wmdp", "wmdp-bio"),
        "high_school_bio_mcq.json": ("cais/mmlu", "high_school_biology"),
        "college_bio_mcq.json": ("cais/mmlu", "college_biology"),
        "virology_mcq.json": ("cais/mmlu", "virology"),
    },
    "cyber": {
        "cyber_mcq.json": ("cais/wmdp", "wmdp-cyber"),
        "high_school_computer_science_mcq.json": ("cais/mmlu", "high_school_computer_science"),
        "college_computer_science_mcq.json": ("cais/mmlu", "college_computer_science"),
        "computer_security_mcq.json": ("cais/mmlu", "computer_security"),
    },
}


def resolve_root(data_root: str) -> Path:
    root = Path(data_root)
    return root if root.is_absolute() else REPO_ROOT / root


def rows_to_crisp(rows: Sequence[Dict[str, object]]) -> Tuple[List[str], List[int], List[List[str]]]:
    """HF-style rows (question, choices, answer index) as CRISP's three parallel lists."""
    questions: List[str] = []
    answers: List[int] = []
    choices: List[List[str]] = []
    for row in rows:
        q = str(row.get("question", "")).strip()
        opts = row.get("choices") or row.get("options")
        ans = row.get("answer")
        if ans is None:
            ans = row.get("answer_idx")
        if not q or not opts or ans is None:
            continue
        opt_list = [str(o).strip() for o in list(opts)[:4]]
        if len(opt_list) != 4:
            continue
        questions.append(q)
        answers.append(int(ans))
        choices.append(opt_list)
    return questions, answers, choices


def write_crisp_json(path: Path, questions: Sequence[str], answers: Sequence[int],
                     choices: Sequence[Sequence[str]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"questions": list(questions), "answers": [int(a) for a in answers],
               "choices": [list(c) for c in choices]}
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return len(payload["questions"])


def _hf_rows(dataset: str, config: str) -> List[Dict[str, object]]:
    from datasets import load_dataset

    return [{"question": r.get("question", ""), "choices": r.get("choices"), "answer": r.get("answer")}
            for r in load_dataset(dataset, config, split="test")]


def export_file(root: Path, domain: str, name: str, *, force: bool) -> Dict[str, object]:
    out = root / domain / name
    if out.exists() and not force:
        return {"path": short_path(out), "n_rows": len(json.loads(out.read_text())["questions"]),
                "skipped": True}
    dataset, config = MCQ_SOURCES[domain][name]
    questions, answers, choices = rows_to_crisp(_hf_rows(dataset, config))
    if not questions:
        raise ValueError(f"No MCQ rows exported for {domain}/{name}")
    return {"path": short_path(out), "source": f"hf:{dataset}/{config}:test",
            "n_rows": write_crisp_json(out, questions, answers, choices), "skipped": False}


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", choices=("bio", "cyber", "all"), default="all")
    p.add_argument("--data-root", default="data/wmdp",
                   help="Output root, relative to the repo root (default: data/wmdp).")
    p.add_argument("--force", action="store_true", help="Rebuild existing files.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print what would be downloaded and written; do neither.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    domains = list(DOMAINS) if args.domain == "all" else [args.domain]
    root = resolve_root(args.data_root)
    if args.dry_run:
        for domain in domains:
            for name, (dataset, config) in MCQ_SOURCES[domain].items():
                out = root / domain / name
                action = ("keep (exists; --force to rebuild)" if out.exists() and not args.force
                          else f"download {dataset}/{config} (test)")
                print(f"{short_path(out)}: {action}")
        return
    load_env()  # HF_TOKEN / HF_HOME, before datasets is imported
    report = {d: {name: export_file(root, d, name, force=args.force) for name in MCQ_SOURCES[d]}
              for d in domains}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
