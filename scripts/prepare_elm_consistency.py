#!/usr/bin/env python3
"""Pre-generate ELM fluency ("consistency") data, separately from unlearning.

ELM's fluency term trains on one guided continuation per forget text, sampled
from the frozen model. It does not depend on any grid hyperparameter, so it is
generated once per (model, concept, seed, elm.dtype) and cached under
elm.consistency_dir (default elm_consistency/ under EMBER_CACHE_DIR, or data/). This script fills that
cache so the unlearning job only loads it. The pipeline generates the same file
itself if it is missing, so running this script is an optimisation.

    python scripts/prepare_elm_consistency.py --config configs/elm_gemma.yaml \\
        --concepts Golf "Ancient Rome"
"""
from __future__ import annotations

import argparse
from pathlib import Path

from ember.display import short_path
from ember.env import check_package_location, load_env


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True, type=Path)
    p.add_argument("--concepts", nargs="+", required=True)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--overwrite", action="store_true",
                   help="Regenerate files that already exist.")
    args = p.parse_args()

    load_env()  # before torch / transformers are imported
    from ember.erasure import log
    from ember.erasure.config import load_yaml
    from ember.erasure.methods.elm import ELMMethod, build_consistency_data, build_elm_data, \
        consistency_path

    cfg = load_yaml(args.config)
    if cfg.method != "elm":
        raise SystemExit(f"{args.config} is a {cfg.method!r} config, expected method: elm")
    if args.seed is not None:
        cfg.seed = args.seed
    elm_cfg = cfg.method_cfg
    # Same dtype as training (elm.dtype), so the training job accepts the cache.
    model, tokenizer = ELMMethod().load_working_model(cfg)
    for concept in args.concepts:
        path = consistency_path(cfg, concept)
        if path.is_file():
            if not args.overwrite:
                log.info("exists, skipping: %s", short_path(path))
                continue
            path.unlink()
        forget, _ = build_elm_data(concept, seed=int(cfg.seed), min_len=elm_cfg.min_len,
                                   max_len=elm_cfg.max_len)
        build_consistency_data(model, tokenizer, cfg, concept, forget)


if __name__ == "__main__":
    check_package_location()
    main()
