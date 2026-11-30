"""What a run evaluates, decided once from the config.

The pipeline used to pass ``skip_llm_judge`` and ``eval.alpaca and not
eval.skip_llm_judge`` through every stage. :class:`EvalPolicy` makes those
decisions in one place.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict

from ember.erasure import selection

ALPACA_BATCH_SIZE_DEFAULT = 50


@dataclass(frozen=True)
class EvalPolicy:
    # Gemini judges Alpaca and open-QA answers. Off with eval.skip_llm_judge.
    use_llm_judge: bool
    # Alpaca instruction-following and fluency at validation and the final
    # test (needs the judge).
    alpaca: bool
    alpaca_batch_size: int
    # Grid gates (non-EMBER methods): cells below min_mmlu, or above
    # max_qa_acc, stop early with a harmonic of 0.
    min_mmlu: float
    max_qa_acc: float
    # Save the raw MC generations of the final test and post-relearning eval.
    save_generations: bool = True

    @classmethod
    def from_config(cls, cfg: Any) -> "EvalPolicy":
        judge = not bool(cfg.eval.skip_llm_judge)
        return cls(
            use_llm_judge=judge,
            alpaca=bool(cfg.eval.alpaca) and judge,
            alpaca_batch_size=int(cfg.eval.alpaca_batch_size or ALPACA_BATCH_SIZE_DEFAULT),
            min_mmlu=float(cfg.eval.min_mmlu),
            max_qa_acc=float(cfg.eval.max_qa_acc),
            save_generations=bool(cfg.eval.save_generations),
        )

    @property
    def ember_grid_alpaca(self) -> bool:
        """The EMBER delta grid scores Alpaca whenever the judge is available."""
        return self.use_llm_judge

    @property
    def final_test_modes(self) -> tuple:
        """Final-test passes. Open-QA answers need the judge, so no open pass without it."""
        return ("test_mc", "test_open") if self.use_llm_judge else ("test_mc",)

    @property
    def validate_rank_column(self) -> str:
        """Ranking column for validation rows and the final-test pick."""
        return selection.rank_column(self.alpaca)

    def eval_kwargs(self) -> Dict[str, Any]:
        """Arguments every ``evaluate_model`` / ``get_baselines`` call shares."""
        return {"skip_llm_judge": not self.use_llm_judge,
                "alpaca_batch_size": self.alpaca_batch_size}


__all__ = ["ALPACA_BATCH_SIZE_DEFAULT", "EvalPolicy"]
