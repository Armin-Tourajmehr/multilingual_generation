#!/usr/bin/env python3
"""Generate the repository's original report suite for EN<->FA runs on CPU."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.translation_reports import run_translation_reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument("--results-dir", type=Path,
                        help="Translation results root; defaults to outputs/translation_directions.")
    parser.add_argument("--models", nargs="+", help="Model keys. Defaults to enabled models with results.")
    parser.add_argument("--skip-aya-chat-report", action="store_true",
                        help="Skip the Aya-text-only confusion report for chat-template models.")
    parser.add_argument("--skip-pos-report", action="store_true",
                        help="Skip the POS-tagged posterior-ratio report.")
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    repo_root = Path(cfg["_repo_root"])
    output_root = Path(cfg["outputs"]["root_dir"])
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    translation_cfg = cfg.get("translation_directions", {})
    results_dir = args.results_dir or (
        output_root / str(translation_cfg.get("output_dir", "translation_directions"))
    )
    selected_models = args.models
    if selected_models is None:
        selected_models = [
            name for name, spec in cfg["models"].items()
            if spec.get("enabled", False) and (results_dir / name / "standard_analysis").is_dir()
        ]
    if not selected_models:
        parser.error(f"No completed standard-analysis partitions found under {results_dir}.")

    try:
        report = run_translation_reports(
            cfg,
            models=selected_models,
            output_root=results_dir,
            include_aya_chat_report=not args.skip_aya_chat_report,
            include_pos_report=not args.skip_pos_report,
        )
    except (FileNotFoundError, OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))

    print("EN↔FA original report suite completed.")
    print(f"Source partitions: {', '.join(report['source_languages'])}")
    print(f"GMM candidate languages: {len(report['candidate_languages'])}")
    print(f"Reports written: {report['num_reports_written']}; skipped: {report['num_reports_skipped']}")
    print(f"Report index: {report['report_index']}")


if __name__ == "__main__":
    main()
