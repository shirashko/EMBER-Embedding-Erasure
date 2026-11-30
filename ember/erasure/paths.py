"""Every output path of one run, computed once from its config.

Everything goes under the config's ``output_root`` (default ``outputs/``)::

    <output_root>/results/<method[_ef]>/<model_safe>/rank<R>/seed<S>/     run_root
        timing.json
        train_<mode>/<concept_safe>/{hps,top_hps,top_hps_valid}.csv
        test_<mode>/final_test_{mc,open}.csv
        test_<mode>/<concept_safe>/relearning.csv
        test_<mode>/<concept_safe>/generations_{final_test,relearning_qa}_mc.jsonl
    <output_root>/checkpoints/<method[_ef]>/<model_safe>/<concept_safe>/  checkpoint(concept)

``_ef`` marks a non-EMBER method run with the EMBER embedding step first.
A relative ``output_root`` is resolved from the repo root.

``ember_cache`` is the EMBER best-delta cache, ``best_embed.csv`` in the EMBER
train folder under the same ``results/``. The EMBER pre-step grid writes it
there.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ember.erasure import io
from ember.utils import _safe_concept, _safe_model_name


GENERATION_FILES = {
    "final": "generations_final_test_mc.jsonl",
    "relearning": "generations_relearning_qa_mc.jsonl",
}


@dataclass(frozen=True)
class RunPaths:
    run_root: Path
    train: Path
    test: Path
    checkpoint_base: Path
    ember_cache: Path

    @classmethod
    def from_config(cls, cfg: Any) -> "RunPaths":
        """Every output path for ``cfg``."""
        method = str(cfg.method).lower()
        mode = cfg.train_eval
        method_dir = io.method_dir_name(method, method != "ember" and bool(cfg.ember_step.enabled))
        model_dir = _safe_model_name(cfg.model_name)
        run_tail = Path(model_dir) / f"rank{cfg.rank}" / f"seed{cfg.seed}"
        out = io.output_base(cfg.output_root)
        base = out / "results"
        run_root = base / method_dir / run_tail
        return cls(
            run_root=run_root,
            train=run_root / f"train_{mode}",
            test=run_root / f"test_{mode}",
            checkpoint_base=out / "checkpoints" / method_dir / model_dir,
            ember_cache=base / "ember" / run_tail / f"train_{mode}" / "best_embed.csv",
        )

    def train_concept(self, concept: str) -> Path:
        return self.train / _safe_concept(concept)

    def test_concept(self, concept: str) -> Path:
        return self.test / _safe_concept(concept)

    def relearning_csv(self, concept: str) -> Path:
        return self.test_concept(concept) / "relearning.csv"

    @property
    def final_mc(self) -> Path:
        return self.test / "final_test_mc.csv"

    @property
    def final_open(self) -> Path:
        return self.test / "final_test_open.csv"

    def generations(self, concept: str, kind: str) -> Path:
        """Raw MC generations of the final test (``kind="final"``) or post-relearning eval."""
        return self.test_concept(concept) / GENERATION_FILES[kind]

    def checkpoint(self, concept: str) -> Path:
        return self.checkpoint_base / _safe_concept(concept)


__all__ = ["GENERATION_FILES", "RunPaths"]
