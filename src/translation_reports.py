"""Run the repository's original report suite on EN<->FA translation runs.

The input partitions are restricted to English and Persian. The posterior
candidate pool remains the full configured GMM language inventory, exactly as
in the main experiment. The functions below reuse the original affinity, NMI,
confusion, token-ratio, Aya prompt, and POS report implementations.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

import numpy as np

from .affinity import (
    summarize_generated_nmi,
    summarize_language,
    summarize_prompt_nmi,
)
from .affinity_plot import save_affinity_report, save_prompt_nmi_plot
from .aya_prompt_tokens import AyaPromptTokenFilter
from .language_confusion import save_language_confusion_report, summarize_language_confusion
from .pos_likelihood import save_pos_likelihood_report, summarize_pos_likelihood
from .token_likelihood import summarize_token_likelihood_ratios, write_token_likelihood_reports
from .translation_directions import configured_directions


def _repo_path(cfg: dict[str, Any], value: str | Path) -> Path:
    path = Path(value)
    if not path.is_absolute():
        path = Path(cfg.get("_repo_root", Path.cwd())) / path
    return path


def _write_index(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("model", "report", "status", "details"))
        writer.writeheader()
        writer.writerows(rows)


def run_translation_reports(
    cfg: dict[str, Any],
    *,
    models: list[str] | None = None,
    output_root: str | Path | None = None,
    include_aya_chat_report: bool = True,
    include_pos_report: bool = True,
) -> dict[str, Any]:
    """Generate the same report families as the main experiment for en/fa only."""
    section = cfg.get("translation_directions", {})
    directions = configured_directions(cfg)
    sources = list(dict.fromkeys(str(item["source_language"]) for item in directions))
    candidates = list(cfg["languages"])
    if not sources or not set(sources).issubset(candidates):
        raise ValueError("Translation source languages must be a non-empty subset of configured GMM languages.")
    enabled_models = [name for name, spec in cfg["models"].items() if spec.get("enabled", False)]
    selected_models = list(models) if models is not None else enabled_models
    unknown = set(selected_models).difference(cfg["models"])
    if unknown:
        raise ValueError(f"Unknown model keys for translation reports: {sorted(unknown)}")

    if output_root is None:
        root = _repo_path(cfg, cfg["outputs"]["root_dir"])
        output_root = root / str(section.get("output_dir", "translation_directions"))
    output_root = Path(output_root)

    index_rows: list[dict[str, str]] = []
    files: list[str] = []
    for model_key in selected_models:
        model_spec = cfg["models"][model_key]
        model_dir = output_root / model_key / "standard_analysis"
        figure_dir = output_root / model_key / "figures"
        figure_dir.mkdir(parents=True, exist_ok=True)
        model_name = str(model_spec.get("model_name", model_key))

        # Figure 1: the original paired prompt/continuation affinity panels,
        # one page for English prompts and one page for Persian prompts.
        affinity_summaries = []
        for direction in directions:
            source = str(direction["source_language"])
            prompt_path = model_dir / "prompt_token_posteriors" / f"{source}.parquet"
            continuation_path = model_dir / "sentence_level_posteriors" / f"{source}.parquet"
            affinity = summarize_language(
                prompt_path,
                continuation_path,
                model=model_name,
                source_language=source,
                target_language=str(direction["target_language"]),
                candidates=candidates,
            )
            if affinity is not None:
                affinity_summaries.append(affinity)
        if affinity_summaries:
            finite_differences = [
                np.abs(np.asarray(summary.difference, dtype=np.float64))[
                    np.isfinite(summary.difference)
                ]
                for summary in affinity_summaries
            ]
            finite_differences = [values for values in finite_differences if values.size]
            difference_limit = max(
                (float(values.max()) for values in finite_differences),
                default=0.01,
            )
            save_affinity_report(
                figure_dir / "figure1_language_affinity.pdf",
                model_name,
                affinity_summaries,
                cfg.get("language_names", {}),
                max(difference_limit, 0.01),
            )
            path = figure_dir / "figure1_language_affinity.pdf"
            files.append(str(path))
            direction_details = ", ".join(
                f"{item['source_language']}->{item['target_language']}" for item in directions
            )
            index_rows.append({"model": model_key, "report": path.name, "status": "written",
                               "details": f"{len(affinity_summaries)} pages: {direction_details}"})
        else:
            index_rows.append({"model": model_key, "report": "figure1_language_affinity.pdf", "status": "skipped",
                               "details": "No paired prompt/output rows with analyzable tokens."})

        # Original token-level NMI report, but pooling only the two source
        # partitions. Each row is classified against all configured GMM labels.
        prompt_nmi = summarize_prompt_nmi(
            model_dir, model=model_name, candidates=candidates, source_languages=sources,
        )
        generated_nmi = summarize_generated_nmi(
            model_dir, model=model_name, candidates=candidates, source_languages=sources,
        )
        nmi_path = figure_dir / "prompt_language_nmi.pdf"
        save_prompt_nmi_plot(
            nmi_path,
            {model_key: prompt_nmi},
            len(sources),
            generated_summaries={model_key: generated_nmi},
        )
        files.append(str(nmi_path))
        index_rows.append({"model": model_key, "report": nmi_path.name, "status": "written",
                           "details": f"Prompt and generated tokens; source partitions: {', '.join(sources)}"})

        # Original confusion matrix report: two input-language rows by all GMM
        # posterior candidate columns, separately for prompt and output tokens.
        confusion_summaries = [
            summarize_language_confusion(
                model_dir, model=model_name, candidates=candidates,
                source_languages=sources, phase=phase,
            )
            for phase in ("prompt", "generated")
        ]
        confusion_pdf = figure_dir / "language_confusion.pdf"
        confusion_csv = figure_dir / "language_confusion.csv"
        save_language_confusion_report(
            confusion_pdf, confusion_csv, model=model_name, summaries=confusion_summaries,
        )
        files.extend((str(confusion_pdf), str(confusion_csv)))
        index_rows.append({"model": model_key, "report": confusion_pdf.name, "status": "written",
                           "details": f"Rows: {', '.join(sources)}; columns: all {len(candidates)} GMM languages"})

        # Original per-token posterior-ratio report, evaluated for English and
        # Persian source prompts against the remaining 19 GMM candidates.
        token_summaries = [
            summarize_token_likelihood_ratios(
                model_dir, model=model_name, candidates=candidates,
                source_languages=sources, phase=phase,
            )
            for phase in ("prompt", "generated")
        ]
        token_paths = write_token_likelihood_reports(
            figure_dir, model=model_name, summaries=token_summaries,
            language_count=len(candidates),
        )
        files.extend(str(path) for path in token_paths)
        index_rows.append({"model": model_key, "report": token_paths[0].name, "status": "written",
                           "details": f"Two source partitions compared with the full {len(candidates)}-language candidate pool"})

        # The Aya text-only prompt confusion report is meaningful only for chat
        # models. The injected target-language instruction is excluded from the
        # Aya content span using its known prefix, while chat-template tokens are
        # excluded by the repository's original filter.
        if include_aya_chat_report and bool(model_spec.get("use_chat_template", False)):
            try:
                from transformers import AutoTokenizer

                runtime = {**cfg["runtime"], **model_spec.get("runtime_overrides", {})}
                tokenizer = AutoTokenizer.from_pretrained(
                    model_spec["model_name"],
                    use_fast=True,
                    trust_remote_code=bool(runtime.get("trust_remote_code", False)),
                )
                instruction_prefixes = {
                    str(item["source_language"]): str(item["instruction"]).strip() + "\n\n"
                    for item in directions
                }
                prompt_filter = AyaPromptTokenFilter(
                    model_dir,
                    model=model_name,
                    languages=candidates,
                    tokenizer=tokenizer,
                    template_kwargs=model_spec.get("chat_template_kwargs") or {},
                    max_input_tokens=int(runtime["max_input_tokens"]),
                    content_prefix_by_language=instruction_prefixes,
                )
                aya_summary = summarize_language_confusion(
                    model_dir, model=model_name, candidates=candidates,
                    source_languages=sources, phase="prompt", aya_prompt_filter=prompt_filter,
                )
                aya_pdf = figure_dir / "aya_prompt_confusion.pdf"
                aya_csv = figure_dir / "aya_prompt_confusion.csv"
                save_language_confusion_report(
                    aya_pdf, aya_csv, model=model_name, summaries=[aya_summary],
                )
                files.extend((str(aya_pdf), str(aya_csv)))
                index_rows.append({"model": model_key, "report": aya_pdf.name, "status": "written",
                                   "details": f"Aya source-text tokens only; rows: {', '.join(sources)}"})
                del tokenizer
            except Exception as exc:
                index_rows.append({"model": model_key, "report": "aya_prompt_confusion.pdf", "status": "skipped",
                                   "details": f"Could not create chat/Aya-only report: {type(exc).__name__}: {exc}"})

        if include_pos_report:
            try:
                pos_summary = summarize_pos_likelihood(
                    model_dir, model=model_name, candidates=candidates, source_languages=sources,
                )
                pos_paths = save_pos_likelihood_report(figure_dir, pos_summary)
                files.extend(str(path) for path in pos_paths)
                index_rows.append({"model": model_key, "report": pos_paths[0].name, "status": "written",
                                   "details": f"Generated text is tagged using each direction's target language: {', '.join(str(item['target_language']) for item in directions)}"})
            except Exception as exc:
                index_rows.append({"model": model_key, "report": "pos_likelihood_ratios.pdf", "status": "skipped",
                                   "details": f"POS report unavailable: {type(exc).__name__}: {exc}"})

    index_path = output_root / "translation_report_index.csv"
    # Running one model at a time should not erase report-index entries for
    # models completed in earlier sessions. Replace only the selected models.
    previous_rows: list[dict[str, str]] = []
    if index_path.exists():
        try:
            with index_path.open("r", encoding="utf-8", newline="") as handle:
                previous_rows = [
                    row for row in csv.DictReader(handle)
                    if str(row.get("model", "")) not in set(selected_models)
                ]
        except Exception as exc:
            print(f"[WARN] Could not preserve previous translation report index ({exc}).")
    _write_index(index_path, previous_rows + index_rows)
    return {
        "models": selected_models,
        "source_languages": sources,
        "candidate_languages": candidates,
        "files": files,
        "report_index": str(index_path),
        "num_reports_written": sum(row["status"] == "written" for row in index_rows),
        "num_reports_skipped": sum(row["status"] == "skipped" for row in index_rows),
    }
