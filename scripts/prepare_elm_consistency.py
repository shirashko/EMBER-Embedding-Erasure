"""Pre-generate ELM fluency ("consistency") data, separately from unlearning.

ELM's fluency term trains on one guided continuation per forget sentence,
sampled from the frozen model (elm_core.generate_consistency_data). It does
not depend on any grid hyper-parameter, so it is generated once per
(model, concept, seed) and cached. This script fills that cache
so the unlearning job (``python -m ember.run_erasure --config configs/elm_*.yaml``)
only loads it. The pipeline generates the same file itself if it is missing,
so running this script is an optimisation, not a requirement.

Usage::

    python scripts/prepare_elm_consistency.py --config configs/elm_qwen.yaml \\
        --concepts "Harry Potter" "Golf"
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from ember.erasure import log  # noqa: E402
from ember.erasure.config import load_yaml  # noqa: E402
from ember.erasure.methods.elm import (build_consistency_data, build_elm_data,  # noqa: E402
                                       consistency_path, elm_torch_dtype)
from ember.erasure.model_loader import load_hf_model  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--concepts", nargs="+", required=True)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--neutral-path", type=str, default=None)
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args()

    cfg = load_yaml(args.config)
    if cfg.method != "elm":
        raise SystemExit(f"{args.config} is a {cfg.method!r} config, expected method: elm")
    if args.seed is not None:
        cfg.seed = args.seed
    if args.neutral_path is not None:
        cfg.neutral_path = args.neutral_path

    # Same dtype as training (elm.dtype), so the cache is accepted there.
    model, tokenizer = load_hf_model(cfg.model_name, cfg.cache_dir,
                                     dtype=elm_torch_dtype(cfg.elm))
    for concept in args.concepts:
        path = consistency_path(cfg, concept)
        if path.is_file():
            if not args.overwrite:
                log.info("exists, skipping: %s", path)
                continue
            path.unlink()
        forget, _ = build_elm_data(concept, seed=int(cfg.seed),
                                   neutral_path=cfg.neutral_path,
                                   min_len=cfg.elm.min_len, max_len=cfg.elm.max_len)
        build_consistency_data(model, tokenizer, cfg, concept, forget)


if __name__ == "__main__":
    main()
