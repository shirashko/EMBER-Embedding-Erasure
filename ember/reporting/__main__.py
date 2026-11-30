"""``python -m ember.reporting <command> [options]``.

Commands (each reads ``**/evaluation/evaluation_summary.json`` under
``--checkpoints-root``; ``<command> --help`` lists its options):

  summary      one row per checkpoint: selected config, train/test scores, relearning
               (default output outputs/reports/summary_table.csv)
  test-table   test-set harmonic, specificity and efficacy per model, concept and method
               (default output outputs/reports/unlearning_test_table.csv)
  seed-scores  per-config test scores for one seed, plus mean/std tables
  compare      reproduce runs against the scores in configs/reproduce/selected_hyperparameters.yaml
               (default output outputs/reports/reproduce_optimal_compare/)
"""
from __future__ import annotations

import sys
from typing import List, Optional

from ember.reporting import compare, seed_scores, summary_table, test_table

COMMANDS = {
    "summary": summary_table,
    "test-table": test_table,
    "seed-scores": seed_scores,
    "compare": compare,
}


def main(argv: Optional[List[str]] = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help") or argv[0] not in COMMANDS:
        print(__doc__)
        sys.exit(0 if argv and argv[0] in ("-h", "--help") else 2)
    command, rest = argv[0], argv[1:]
    sys.argv = [f"python -m ember.reporting {command}"] + rest
    COMMANDS[command].main()


if __name__ == "__main__":
    main()
