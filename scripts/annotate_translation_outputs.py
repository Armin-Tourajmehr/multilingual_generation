#!/usr/bin/env python3
"""Add target-language POS annotations to saved EN<->FA translation outputs."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.translation_postprocess import annotate_translation_outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument("--models", nargs="+", help="Model keys; defaults to enabled models.")
    parser.add_argument("--batch-size", type=int, default=65536)
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    try:
        cfg = load_config(args.config)
        results = annotate_translation_outputs(
            cfg,
            models=args.models,
            batch_size=args.batch_size,
            progress=lambda message: print(message, flush=True),
        )
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    for model, source, target, result in results:
        print(
            f"[{model}/{source}_to_{target}] status={result.status}, "
            f"token_rows={result.num_rows:,}, samples={result.num_samples:,}",
            flush=True,
        )
    print("Translation POS annotation completed.", flush=True)


if __name__ == "__main__":
    main()
