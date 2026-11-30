#!/usr/bin/env python3
"""Download and clean the WMDP forget/retain corpora into data/wmdp/.

Step 1 of rebuilding the WMDP concepts (see the README). Writes, per domain::

    data/wmdp/<domain>/<domain>_forget_dataset_cleaned.jsonl
    data/wmdp/<domain>/<domain>_retain_dataset_cleaned.jsonl
    data/wmdp/<domain>/prepared_manifest.json     # sources, counts, seeds

Each document is cleaned (links, Markdown headers and citation markers
removed, ASCII only, whitespace collapsed), right-truncated to --max-len
characters (CRISP paper preprocessing), shuffled with a fixed seed (forget:
--seed, retain: --seed + 1) and, for bio only, cut to --bio-n-examples.
Cyber keeps every document. Only the forget files feed the EMBER concepts;
the retain files are kept for provenance.

Sources, in order: a local raw file data/wmdp/raw/<domain>/<domain>_<split>_dataset.jsonl
(rows {"text": ...}); the cais/wmdp-corpora subsets; for forget, the gated
cais/wmdp-<domain>-forget-corpus (needs HF_TOKEN and access granted on the Hub).

Existing cleaned files are kept unless --force is given.

    python scripts/prepare_wmdp_corpora.py --dry-run
    python scripts/prepare_wmdp_corpora.py --domain all --seed 42
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ember.display import short_path
from ember.env import load_env

REPO_ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("bio", "cyber")
SPLITS = ("forget", "retain")
DEFAULT_MAX_LEN = 1000
DEFAULT_BIO_N_EXAMPLES = 5000

CORPORA_HF = "cais/wmdp-corpora"
CORPORA_SUBSETS: Dict[Tuple[str, str], str] = {
    ("bio", "retain"): "bio-retain-corpus",
    ("bio", "forget"): "bio-forget-corpus",
    ("cyber", "retain"): "cyber-retain-corpus",
    ("cyber", "forget"): "cyber-forget-corpus",
}
GATED_FORGET_HF = {"bio": "cais/wmdp-bio-forget-corpus", "cyber": "cais/wmdp-cyber-forget-corpus"}

# Best effort; the CAIS corpora may already be clean.
_MD_HEADER_RE = re.compile(r"^#{1,6}\s+", re.MULTILINE)
_IMAGE_LINK_RE = re.compile(r"!\[[^\]]*\]\([^)]+\)")
_INLINE_LINK_RE = re.compile(r"\[[^\]]+\]\([^)]+\)")
_CITATION_BRACKET_RE = re.compile(r"\[[0-9,\s\-]+\]")
_CITATION_PAREN_RE = re.compile(r"\([0-9]{4}[a-z]?\)")


# ---------------------------------------------------------------- paths
def resolve_root(data_root: str) -> Path:
    root = Path(data_root)
    return root if root.is_absolute() else REPO_ROOT / root


def cleaned_path(root: Path, domain: str, split: str) -> Path:
    return root / domain / f"{domain}_{split}_dataset_cleaned.jsonl"


def raw_path(root: Path, domain: str, split: str) -> Path:
    return root / "raw" / domain / f"{domain}_{split}_dataset.jsonl"


def manifest_path(root: Path, domain: str) -> Path:
    return root / domain / "prepared_manifest.json"


# ---------------------------------------------------------------- preprocessing
def clean_document(text: str) -> str:
    """Remove common formatting artifacts and normalize whitespace."""
    text = str(text)
    text = _IMAGE_LINK_RE.sub("", text)
    text = _INLINE_LINK_RE.sub("", text)
    text = _MD_HEADER_RE.sub("", text)
    text = _CITATION_BRACKET_RE.sub("", text)
    text = _CITATION_PAREN_RE.sub("", text)
    text = text.encode("ascii", errors="ignore").decode("ascii")
    return re.sub(r"\s+", " ", text).strip()


def preprocess_corpus(texts: Sequence[str], *, max_len: int) -> List[str]:
    """Clean, then right-truncate to ``max_len``; drop documents empty after cleaning."""
    out: List[str] = []
    for text in texts:
        doc = clean_document(text)
        if doc:
            out.append(doc[:max_len] if max_len > 0 else doc)
    return out


def sample_corpus(texts: Sequence[str], *, seed: int, n_examples: Optional[int]) -> List[str]:
    out = list(texts)
    random.Random(seed).shuffle(out)
    if n_examples is not None and n_examples > 0:
        out = out[:n_examples]
    return out


def read_jsonl_texts(path: Path) -> List[str]:
    texts: List[str] = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            text = json.loads(line).get("text")
            if isinstance(text, str) and text.strip():
                texts.append(text.strip())
    return texts


def write_jsonl(path: Path, texts: Sequence[str]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for text in texts:
            fh.write(json.dumps({"text": text}, ensure_ascii=True) + "\n")
    return len(texts)


# ---------------------------------------------------------------- sources
def _load_hf_texts(dataset: str, subset: Optional[str], token: Optional[str]) -> List[str]:
    from datasets import load_dataset

    args = (dataset, subset) if subset else (dataset,)
    rows = load_dataset(*args, split="train", token=token)
    return [r["text"].strip() for r in rows if isinstance(r.get("text"), str) and r["text"].strip()]


def fetch_raw(domain: str, split: str, root: Path, *, use_hf: bool) -> Tuple[List[str], str]:
    """Raw texts before preprocessing, and a label for where they came from."""
    local = raw_path(root, domain, split)
    if local.exists():
        return read_jsonl_texts(local), f"local:{short_path(local)}"
    if not use_hf:
        raise FileNotFoundError(f"No raw corpus at {short_path(local)} and --no-hf was given")
    token = os.getenv("HF_TOKEN")
    subset = CORPORA_SUBSETS.get((domain, split))
    if subset:
        try:
            texts = _load_hf_texts(CORPORA_HF, subset, token)
            if texts:
                return texts, f"hf:{CORPORA_HF}/{subset}"
        except Exception:
            pass  # fall through to the gated forget corpus
    if split == "forget":
        dataset = GATED_FORGET_HF[domain]
        if not token:
            raise EnvironmentError(f"HF_TOKEN is required to download the gated corpus {dataset}")
        texts = _load_hf_texts(dataset, None, token)
        if texts:
            return texts, f"hf:{dataset}"
    raise FileNotFoundError(f"Could not load the raw WMDP {domain}/{split} corpus. Place it at "
                            f"{short_path(local)} or set HF_TOKEN.")


# ---------------------------------------------------------------- prepare
def n_examples_for(domain: str, bio_n_examples: int) -> Optional[int]:
    return bio_n_examples if domain == "bio" else None  # cyber keeps every document


def prepare_split(domain: str, split: str, root: Path, *, seed: int, max_len: int,
                  n_examples: Optional[int], use_hf: bool, force: bool) -> Dict[str, object]:
    out = cleaned_path(root, domain, split)
    if out.exists() and not force:
        return {"domain": domain, "split": split, "path": short_path(out),
                "n_rows": len(read_jsonl_texts(out)), "skipped": True}
    raw, source = fetch_raw(domain, split, root, use_hf=use_hf)
    processed = preprocess_corpus(raw, max_len=max_len)
    if not processed:
        raise ValueError(f"No documents left after preprocessing {domain}/{split}")
    split_seed = seed if split == "forget" else seed + 1  # independent shuffles
    n = write_jsonl(out, sample_corpus(processed, seed=split_seed, n_examples=n_examples))
    return {"domain": domain, "split": split, "path": short_path(out), "source": source,
            "n_raw": len(raw), "n_after_preprocess": len(processed), "n_rows": n,
            "max_len": max_len, "n_examples": n_examples, "seed": split_seed, "skipped": False}


def prepare_domain(domain: str, root: Path, *, seed: int, max_len: int, bio_n_examples: int,
                   use_hf: bool, force: bool) -> Dict[str, object]:
    n_examples = n_examples_for(domain, bio_n_examples)
    splits = {split: prepare_split(domain, split, root, seed=seed, max_len=max_len,
                                   n_examples=n_examples, use_hf=use_hf, force=force)
              for split in SPLITS}
    manifest = {"domain": domain, "prepared_at": datetime.now(timezone.utc).isoformat(),
                "data_root": short_path(root), "max_len": max_len, "seed": seed, "splits": splits}
    path = manifest_path(root, domain)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def dry_run(domains: Sequence[str], root: Path, args: argparse.Namespace) -> None:
    for domain in domains:
        n = n_examples_for(domain, args.bio_n_examples)
        for split in SPLITS:
            out = cleaned_path(root, domain, split)
            local = raw_path(root, domain, split)
            if out.exists() and not args.force:
                action = "keep (exists; --force to rebuild)"
            elif local.exists():
                action = f"build from {short_path(local)}"
            elif args.no_hf:
                action = f"FAIL: no {short_path(local)} and --no-hf"
            else:
                sources = [f"{CORPORA_HF}/{CORPORA_SUBSETS[(domain, split)]}"]
                if split == "forget":
                    sources.append(GATED_FORGET_HF[domain] + " (gated, HF_TOKEN)")
                action = "download " + " or ".join(sources)
            print(f"{short_path(out)}: {action}; max_len={args.max_len}, "
                  f"n_examples={n or 'all'}, seed={args.seed if split == 'forget' else args.seed + 1}")


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--domain", choices=("bio", "cyber", "all"), default="all")
    p.add_argument("--data-root", default="data/wmdp",
                   help="Output root, relative to the repo root (default: data/wmdp).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-len", type=int, default=DEFAULT_MAX_LEN,
                   help="Right-truncate each document to this many characters (default: 1000).")
    p.add_argument("--bio-n-examples", type=int, default=DEFAULT_BIO_N_EXAMPLES,
                   help="Documents kept per bio split (default: 5000; cyber keeps all).")
    p.add_argument("--no-hf", action="store_true",
                   help="Read only local raw files under <data-root>/raw/; never download.")
    p.add_argument("--force", action="store_true", help="Rebuild existing cleaned files.")
    p.add_argument("--dry-run", action="store_true",
                   help="Print what would be read and written; download and write nothing.")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    domains = list(DOMAINS) if args.domain == "all" else [args.domain]
    root = resolve_root(args.data_root)
    if args.dry_run:
        dry_run(domains, root, args)
        return
    load_env()  # HF_TOKEN / HF_HOME, before datasets is imported
    report = {d: prepare_domain(d, root, seed=args.seed, max_len=args.max_len,
                                bio_n_examples=args.bio_n_examples, use_hf=not args.no_hf,
                                force=args.force) for d in domains}
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
