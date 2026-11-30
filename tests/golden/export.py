#!/usr/bin/env python3
"""Write golden fixtures: one JSON per committed run config (see probe.py).

Run from the repo root on the commit whose behaviour is the reference:

    python -m tests.golden.export            # all configs
    python -m tests.golden.export --check    # exit 1 if any fixture would change

A commit that changes behaviour on purpose re-runs this and commits the
updated fixtures together with the change.
"""
from __future__ import annotations

import argparse
import json
import sys

from tests.golden.probe import FIXTURE_DIR, fixture_path, observe, run_config_paths


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--check", action="store_true", help="Only report differences.")
    args = p.parse_args()
    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    configs = run_config_paths()
    wanted = {fixture_path(c) for c in configs}
    changed = [str(f.name) for f in FIXTURE_DIR.glob("*.json") if f not in wanted]
    for c in configs:
        text = json.dumps(observe(c), indent=1, sort_keys=True, ensure_ascii=False) + "\n"
        f = fixture_path(c)
        if not f.exists() or f.read_text(encoding="utf-8") != text:
            changed.append(f.name)
            if not args.check:
                f.write_text(text, encoding="utf-8")
    if not args.check:
        for f in FIXTURE_DIR.glob("*.json"):
            if f not in wanted:
                f.unlink()
    print(f"{len(configs)} configs; {len(changed)} fixture(s) {'differ' if args.check else 'written/removed'}")
    for name in sorted(changed):
        print("  ", name)
    return 1 if (args.check and changed) else 0


if __name__ == "__main__":
    sys.exit(main())
