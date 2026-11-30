#!/usr/bin/env python3
"""Recompute prompt confusion for Aya text tokens in saved chat-formatted runs."""
from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.aya_prompt_tokens import AyaPromptTokenFilter
from src.language_confusion import save_language_confusion_report, summarize_language_confusion
from src.token_reports import parse_report_args


def main() -> None:
    options = parse_report_args(__doc__, default_phase="prompt", default_models=("llama3_1_8b", "qwen"))
    from transformers import AutoTokenizer

    cfg = options.config
    for model in options.models:
        spec = cfg["models"][model]
        if not spec.get("use_chat_template", False):
            raise SystemExit(f"[{model}] The run config must enable use_chat_template for this report.")
        runtime = {**cfg["runtime"], **spec.get("runtime_overrides", {})}
        model_dir = options.results_dir / model
        figures = options.output_dir / model / "figures"
        pdf_path = figures / "aya_prompt_confusion.pdf"
        csv_path = figures / "aya_prompt_confusion.csv"
        try:
            print(f"[{model}] Loading tokenizer for {spec['model_name']}.", flush=True)
            tokenizer = AutoTokenizer.from_pretrained(
                spec["model_name"], use_fast=True,
                trust_remote_code=runtime.get("trust_remote_code", False),
            )
            prompt_filter = AyaPromptTokenFilter(
                model_dir, model=model, languages=options.candidates, tokenizer=tokenizer,
                template_kwargs=spec.get("chat_template_kwargs") or {},
                max_input_tokens=runtime["max_input_tokens"],
            )
            summary = summarize_language_confusion(
                model_dir, model=model, candidates=options.candidates, phase="prompt",
                source_languages=options.source_languages,
                layers=options.layers, aya_prompt_filter=prompt_filter,
            )
            if not prompt_filter.kept_rows:
                raise ValueError("No Aya text token scores remained in the selected layers.")
            save_language_confusion_report(pdf_path, csv_path, model=model, summaries=[summary])
        except (OSError, ValueError) as exc:
            raise SystemExit(f"[{model}] {exc}") from None
        print(f"[{model}] Kept {prompt_filter.kept_rows:,} of {prompt_filter.total_rows:,} token-layer rows.")
        print(f"[{model}] Wrote {pdf_path.resolve()} and {csv_path.resolve()}.")


if __name__ == "__main__":
    main()
