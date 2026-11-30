#!/usr/bin/env python3
"""Generate a small controlled comparison from original saved prompt IDs."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.modeling import load_model, release_model
from src.prompt_boundary import diagnose_boundaries, generation_options, read_saved_examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/local_config.yaml")
    parser.add_argument("--model", required=True, help="Model key from the run config; may be disabled there.")
    parser.add_argument("--language", default="ar")
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--results-dir", type=Path, help="Directory containing the saved model result folders.")
    parser.add_argument("--output-dir", type=Path, help="New directory for diagnostic outputs.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--compare-token-types", action="store_true",
                        help="Test both EOS formats with tokenizer-default token_type_ids and with that field omitted (four conditions).")
    parser.add_argument("--greedy", action="store_true", help="Use greedy decoding for all conditions.")
    parser.add_argument("--max-new-tokens", type=int)
    parser.add_argument("--min-new-tokens", type=int, help="Override for all conditions, e.g. 0 to allow early EOS.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.model not in cfg["models"] or args.language not in cfg["languages"] or args.samples <= 0:
        parser.error("Select a configured model/language and a positive --samples count.")
    spec = cfg["models"][args.model]
    if spec.get("use_chat_template", False):
        parser.error("This boundary diagnostic is intended for base models with use_chat_template: false.")
    repo_root = Path(cfg["_repo_root"])
    root = Path(cfg["outputs"]["root_dir"])
    if not root.is_absolute():
        root = repo_root / root
    results = args.results_dir or root / cfg["outputs"]["result_dir"]
    source = results / args.model / "generated_outputs" / f"{args.language}.parquet"
    examples = read_saved_examples(source, args.model, args.language, args.samples)
    runtime = dict(cfg["runtime"])
    runtime.update(spec.get("runtime_overrides", {}))
    seed = cfg["project"].get("seed", 42) if args.seed is None else args.seed
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_dir or root / "diagnostics" / args.model / args.language / f"prompt_boundaries_{timestamp}"
    print(f"Reading {len(examples)} saved prompts from {source}", flush=True)
    print(f"Writing the comparison to {output}", flush=True)
    loaded = load_model(args.model, spec, runtime)
    try:
        options = generation_options(
            cfg["generation"], greedy=args.greedy, max_new_tokens=args.max_new_tokens,
            min_new_tokens=args.min_new_tokens, pad_id=loaded.tokenizer.pad_token_id,
        )
        report = diagnose_boundaries(
            loaded, examples, runtime, options, output, seed=seed,
            compare_token_types=args.compare_token_types,
            metadata=dict(config_path=str(args.config.resolve()), source_path=str(source.resolve()),
                          language=args.language),
            progress=lambda message: print(message, flush=True),
        )
        for row in report["summaries"]:
            fraction = row["whitespace_character_fraction"]
            share = f"{fraction:.1%}" if fraction is not None else "n/a (empty decoded text)"
            unknown = row["unknown_token_fraction"]
            unknown_share = f"{unknown:.1%}" if unknown is not None else "n/a (no generated tokens)"
            print(f"{row['condition']}: {row['samples']} samples, {row['blank_outputs']} blank, "
                  f"{share} whitespace characters, {unknown_share} UNK tokens", flush=True)
        print(f"Diagnostic completed: {output.resolve()}", flush=True)
    finally:
        release_model(loaded)


if __name__ == "__main__":
    main()
