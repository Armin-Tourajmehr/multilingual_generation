#!/usr/bin/env python3
"""Recreate EN<->FA reports and layer-wise plots from saved outputs (no model/GPU load)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config
from src.translation_directions import configured_directions, rebuild_translation_summaries


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "config.yaml")
    parser.add_argument("--results-dir", type=Path,
                        help="Translation results root; defaults to outputs/translation_directions.")
    parser.add_argument("--models", nargs="+",
                        help="Model keys to plot, e.g. mgpt qwen. Defaults to every model with saved results.")
    parser.add_argument("--skip-aya-chat-report", action="store_true",
                        help="Skip the Aya-text-only confusion report for chat-template models.")
    parser.add_argument("--skip-pos-report", action="store_true",
                        help="Skip the POS-tagged posterior-ratio report.")
    parser.add_argument("--skip-detailed-plots", action="store_true",
                        help="Generate only the original repository report suite.")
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
            name for name in cfg["models"]
            if (results_dir / name / "standard_analysis").is_dir()
        ]
    if not selected_models:
        parser.error(f"No completed standard-analysis partitions found under {results_dir}.")
    missing = [name for name in selected_models if name not in cfg["models"]]
    if missing:
        parser.error(f"Unknown model keys: {missing}. Available: {list(cfg['models'])}")

    # Recover cumulative per-model totals from saved run_metadata.json files.
    # This is useful when an earlier multi-model process crashed before writing
    # its root-level summaries, even though a previous model had finished.
    summary_paths = rebuild_translation_summaries(results_dir)
    print(f"Run summary: {summary_paths['run_summary']}")
    print(f"Generation counts: {summary_paths['generation_counts']}")

    # Import heavier CPU/report dependencies only after parsing arguments.
    from src.translation_reports import run_translation_reports
    from src.translation_plots import plot_translation_results

    report = run_translation_reports(
        cfg,
        models=selected_models,
        output_root=results_dir,
        include_aya_chat_report=not args.skip_aya_chat_report,
        include_pos_report=not args.skip_pos_report,
    )
    print("EN↔FA original report suite completed.")
    print(f"Models: {', '.join(selected_models)}")
    print(f"Source partitions: {', '.join(report['source_languages'])}")
    print(f"GMM candidate languages: {len(report['candidate_languages'])}")
    print(f"Reports written: {report['num_reports_written']}; skipped: {report['num_reports_skipped']}")
    print(f"Report index: {report['report_index']}")

    if not args.skip_detailed_plots:
        directions = [item["name"] for item in configured_directions(cfg)]
        detailed_root = results_dir / "translation_plots"
        detailed = plot_translation_results(
            results_dir,
            detailed_root,
            models=selected_models,
            directions=directions,
            languages=list(cfg["languages"]),
            language_names=cfg.get("language_names", {}),
        )
        print("Detailed layer-wise translation plots completed.")
        print(f"Plot files written: {detailed['num_plot_files']}")
        print(f"Detailed plot directory: {detailed_root}")
        print(f"Summary report: {detailed['report']}")


if __name__ == "__main__":
    main()
