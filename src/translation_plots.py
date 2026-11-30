"""CPU-side plots and tabular reports for the EN<->FA translation experiment.

The plotter consumes the saved sample-level mean posteriors and generated-output
metadata from ``src.translation_directions``. It never loads a language model,
PCA checkpoint, or GMM checkpoint, so it can be run after the GPU job on CPU.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


POSTERIOR_PREFIX = "P_"
REQUIRED_SUMMARY_COLUMNS = {
    "model", "direction", "source_language", "target_language",
    "sample_id", "layer", "num_output_tokens",
}
REQUIRED_OUTPUT_COLUMNS = {
    "model", "direction", "source_language", "target_language",
    "sample_id", "generated_text", "generated_token_count",
}


@dataclass
class DirectionPlotData:
    model: str
    direction: str
    source_language: str
    target_language: str
    summary: pd.DataFrame
    outputs: pd.DataFrame
    metadata: dict[str, Any]


def _read_csv_required(path: Path, required: set[str], description: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing {description}: {path}")
    frame = pd.read_csv(path)
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{description} is missing columns: {sorted(missing)}")
    return frame


def load_direction_data(
    results_dir: str | Path,
    *,
    model: str,
    direction: str,
    languages: Iterable[str],
) -> DirectionPlotData:
    """Load one model/direction result and validate its posterior columns."""
    directory = Path(results_dir) / model / direction
    summary = _read_csv_required(
        directory / "sample_layer_summary.csv",
        REQUIRED_SUMMARY_COLUMNS,
        "sample_layer_summary.csv",
    )
    outputs = _read_csv_required(
        directory / "generated_outputs.csv",
        REQUIRED_OUTPUT_COLUMNS,
        "generated_outputs.csv",
    )
    language_list = list(languages)
    posterior_columns = [f"{POSTERIOR_PREFIX}{language}" for language in language_list]
    missing = set(posterior_columns) - set(summary.columns)
    if missing:
        raise ValueError(
            f"{directory / 'sample_layer_summary.csv'} is missing posterior columns: {sorted(missing)}"
        )
    if summary.empty:
        raise ValueError(
            f"No token posterior summaries exist for {model}/{direction}. "
            "The model may have generated empty outputs or no analyzable tokens."
        )

    for column in ["layer", "num_output_tokens", *posterior_columns]:
        summary[column] = pd.to_numeric(summary[column], errors="coerce")
    summary = summary.dropna(subset=["layer", *posterior_columns]).copy()
    summary["layer"] = summary["layer"].astype(int)
    if summary.empty:
        raise ValueError(f"No valid posterior rows remain for {model}/{direction}.")

    outputs["generated_token_count"] = pd.to_numeric(
        outputs["generated_token_count"], errors="coerce"
    ).fillna(0).astype(int)
    outputs["generated_text"] = outputs["generated_text"].fillna("").astype(str)
    metadata_path = directory / "run_metadata.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.exists() else {}

    source_values = summary["source_language"].dropna().astype(str).unique().tolist()
    target_values = summary["target_language"].dropna().astype(str).unique().tolist()
    if len(source_values) != 1 or len(target_values) != 1:
        raise ValueError(f"Expected one source and target language in {directory}.")
    return DirectionPlotData(
        model=model,
        direction=direction,
        source_language=source_values[0],
        target_language=target_values[0],
        summary=summary,
        outputs=outputs,
        metadata=metadata,
    )


def _language_stats(data: DirectionPlotData, languages: list[str]) -> pd.DataFrame:
    """Calculate equally weighted per-sample posterior means, CIs and argmax shares."""
    posterior_columns = [f"{POSTERIOR_PREFIX}{language}" for language in languages]
    rows: list[dict[str, Any]] = []
    for layer, group in data.summary.groupby("layer", sort=True):
        values = group[posterior_columns].to_numpy(dtype=np.float64)
        n_samples = int(group["sample_id"].nunique())
        means = np.nanmean(values, axis=0)
        if values.shape[0] > 1:
            stds = np.nanstd(values, axis=0, ddof=1)
        else:
            stds = np.zeros(len(languages), dtype=np.float64)
        counts = np.sum(np.isfinite(values), axis=0)
        sems = np.divide(stds, np.sqrt(np.maximum(counts, 1)))
        predictions = np.nanargmax(values, axis=1)
        argmax_counts = np.bincount(predictions, minlength=len(languages))
        argmax_shares = argmax_counts / max(len(predictions), 1)

        for index, language in enumerate(languages):
            rows.append({
                "model": data.model,
                "direction": data.direction,
                "source_language": data.source_language,
                "target_language": data.target_language,
                "layer": int(layer),
                "language": language,
                "posterior_mean": float(means[index]),
                "posterior_std": float(stds[index]),
                "posterior_ci95_low": float(means[index] - 1.96 * sems[index]),
                "posterior_ci95_high": float(means[index] + 1.96 * sems[index]),
                "argmax_share": float(argmax_shares[index]),
                "n_samples": n_samples,
            })
    return pd.DataFrame(rows)


def _output_statistics(data: DirectionPlotData) -> dict[str, Any]:
    outputs = data.outputs
    tokens = outputs["generated_token_count"].to_numpy(dtype=np.float64)
    lengths = outputs["generated_text"].str.len().to_numpy(dtype=np.float64)
    total = int(len(outputs))
    nonempty = int(np.count_nonzero(outputs["generated_text"].str.strip().to_numpy()))
    return {
        "model": data.model,
        "direction": data.direction,
        "source_language": data.source_language,
        "target_language": data.target_language,
        "source_partition_rows_available": int(data.metadata.get("source_partition_rows_available", total)),
        "generated_outputs": total,
        "outputs_with_text": nonempty,
        "empty_output_rate": float(1 - nonempty / total) if total else np.nan,
        "mean_generated_tokens": float(np.mean(tokens)) if total else np.nan,
        "median_generated_tokens": float(np.median(tokens)) if total else np.nan,
        "mean_generated_characters": float(np.mean(lengths)) if total else np.nan,
        "analyzed_tokens": int(data.metadata.get("num_analyzed_tokens", 0)),
    }


def _matplotlib():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.ticker import PercentFormatter

    return matplotlib, plt, PdfPages, PercentFormatter


def _save_figure(fig, base_path: Path, *, dpi: int = 180) -> list[Path]:
    base_path.parent.mkdir(parents=True, exist_ok=True)
    outputs = [base_path.with_suffix(".pdf"), base_path.with_suffix(".png")]
    fig.savefig(outputs[0], bbox_inches="tight")
    fig.savefig(outputs[1], dpi=dpi, bbox_inches="tight")
    return outputs


def _display_name(language: str, language_names: dict[str, str] | None) -> str:
    if language_names and language in language_names:
        return f"{language_names[language]} ({language})"
    return language


def _plot_posterior_heatmap(
    stats: pd.DataFrame,
    *,
    data: DirectionPlotData,
    languages: list[str],
    language_names: dict[str, str] | None,
    out_dir: Path,
) -> list[Path]:
    _, plt, _, _ = _matplotlib()
    matrix = (
        stats.pivot(index="language", columns="layer", values="posterior_mean")
        .reindex(languages)
    )
    fig, ax = plt.subplots(figsize=(max(9, 0.42 * matrix.shape[1]), max(6, 0.34 * len(languages))))
    image = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", interpolation="nearest", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns.astype(int), rotation=0)
    ax.set_yticks(np.arange(len(languages)))
    ax.set_yticklabels([_display_name(lang, language_names) for lang in languages])
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("GMM language")
    ax.set_title(f"All-language posterior heatmap — {data.model} / {data.direction}")
    colorbar = fig.colorbar(image, ax=ax, pad=0.02)
    colorbar.set_label("Mean posterior (sample-weighted)")
    fig.tight_layout()
    paths = _save_figure(fig, out_dir / "all_language_posterior_heatmap")
    plt.close(fig)
    return paths


def _plot_all_language_curves(
    stats: pd.DataFrame,
    *,
    data: DirectionPlotData,
    languages: list[str],
    language_names: dict[str, str] | None,
    out_dir: Path,
) -> list[Path]:
    _, plt, _, _ = _matplotlib()
    fig, ax = plt.subplots(figsize=(13, 7))
    for language in languages:
        group = stats[stats["language"] == language].sort_values("layer")
        if group.empty:
            continue
        emphasis = language in {data.source_language, data.target_language}
        ax.plot(
            group["layer"], group["posterior_mean"],
            label=_display_name(language, language_names),
            linewidth=2.6 if emphasis else 1.0,
            alpha=1.0 if emphasis else 0.72,
            marker="o" if emphasis else None,
            markersize=3,
        )
    ax.set_ylim(0, 1)
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Mean posterior")
    ax.set_title(f"Layer-wise posterior across all GMM languages — {data.model} / {data.direction}")
    ax.grid(True, alpha=0.25)
    ax.legend(ncol=2, fontsize=8, loc="best")
    fig.tight_layout()
    paths = _save_figure(fig, out_dir / "all_language_posterior_by_layer")
    plt.close(fig)
    return paths


def _plot_source_target_curves(
    stats: pd.DataFrame,
    *,
    data: DirectionPlotData,
    language_names: dict[str, str] | None,
    out_dir: Path,
) -> list[Path]:
    _, plt, _, _ = _matplotlib()
    fig, ax = plt.subplots(figsize=(10.5, 6))
    selected = [data.source_language, data.target_language]
    for language in selected:
        group = stats[stats["language"] == language].sort_values("layer")
        if group.empty:
            continue
        label = "Source" if language == data.source_language else "Target"
        ax.plot(group["layer"], group["posterior_mean"], marker="o", markersize=3,
                linewidth=2.3, label=f"{label}: {_display_name(language, language_names)}")
        ax.fill_between(
            group["layer"].to_numpy(dtype=float),
            group["posterior_ci95_low"].to_numpy(dtype=float),
            group["posterior_ci95_high"].to_numpy(dtype=float),
            alpha=0.16,
        )
    ax.set_ylim(0, 1)
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Mean posterior across samples")
    ax.set_title(f"Source vs target language posterior — {data.model} / {data.direction}")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    paths = _save_figure(fig, out_dir / "source_target_posterior_by_layer")
    plt.close(fig)
    return paths


def _plot_target_dominance(
    stats: pd.DataFrame,
    *,
    data: DirectionPlotData,
    language_names: dict[str, str] | None,
    out_dir: Path,
) -> list[Path]:
    _, plt, _, PercentFormatter = _matplotlib()
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    for language, role in ((data.target_language, "Target"), (data.source_language, "Source")):
        group = stats[stats["language"] == language].sort_values("layer")
        if not group.empty:
            ax.plot(
                group["layer"], group["argmax_share"], marker="o", markersize=3,
                linewidth=2.2, label=f"{role}: {_display_name(language, language_names)}",
            )
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Share of samples where language has highest posterior")
    ax.set_title(f"Source/target argmax share by layer — {data.model} / {data.direction}")
    ax.grid(True, alpha=0.25)
    ax.legend()
    fig.tight_layout()
    paths = _save_figure(fig, out_dir / "target_source_argmax_share")
    plt.close(fig)
    return paths


def _plot_argmax_stack(
    stats: pd.DataFrame,
    *,
    data: DirectionPlotData,
    languages: list[str],
    language_names: dict[str, str] | None,
    out_dir: Path,
) -> list[Path]:
    _, plt, _, PercentFormatter = _matplotlib()
    pivot = (
        stats.pivot(index="layer", columns="language", values="argmax_share")
        .reindex(columns=languages)
        .sort_index()
    )
    layers = pivot.index.to_numpy(dtype=float)
    values = np.nan_to_num(pivot.to_numpy(dtype=float), nan=0.0).T
    fig, ax = plt.subplots(figsize=(13, 6.5))
    ax.stackplot(layers, values, labels=[_display_name(lang, language_names) for lang in languages], alpha=0.9)
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Share of samples assigned to each language")
    ax.set_title(f"All-language argmax distribution by layer — {data.model} / {data.direction}")
    ax.legend(ncol=3, fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    paths = _save_figure(fig, out_dir / "all_language_argmax_distribution")
    plt.close(fig)
    return paths


def _plot_final_layer(
    stats: pd.DataFrame,
    *,
    data: DirectionPlotData,
    languages: list[str],
    language_names: dict[str, str] | None,
    out_dir: Path,
) -> list[Path]:
    _, plt, _, _ = _matplotlib()
    final_layer = int(stats["layer"].max())
    frame = stats[stats["layer"] == final_layer].sort_values("posterior_mean", ascending=True)
    labels = [_display_name(lang, language_names) for lang in frame["language"]]
    fig, ax = plt.subplots(figsize=(10, max(6, 0.32 * len(frame))))
    ax.barh(labels, frame["posterior_mean"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Mean posterior")
    ax.set_ylabel("GMM language")
    ax.set_title(f"Final-layer language posterior — {data.model} / {data.direction} (layer {final_layer})")
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    paths = _save_figure(fig, out_dir / "final_layer_language_posterior")
    plt.close(fig)
    return paths


def _plot_output_lengths(data: DirectionPlotData, out_dir: Path) -> list[Path]:
    _, plt, _, _ = _matplotlib()
    values = data.outputs["generated_token_count"].to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    if len(values):
        bins = min(40, max(8, int(np.sqrt(len(values)))))
        ax.hist(values, bins=bins, edgecolor="black", linewidth=0.45)
        ax.axvline(float(np.mean(values)), linestyle="--", linewidth=1.7,
                   label=f"Mean = {np.mean(values):.1f} tokens")
        ax.legend()
    ax.set_xlabel("Generated token count")
    ax.set_ylabel("Number of outputs")
    ax.set_title(f"Generated output lengths — {data.model} / {data.direction}")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    paths = _save_figure(fig, out_dir / "generated_output_length_distribution")
    plt.close(fig)
    return paths


def _plot_direction_comparison(
    model_data: dict[str, DirectionPlotData],
    stats_by_direction: dict[str, pd.DataFrame],
    *,
    language_names: dict[str, str] | None,
    out_dir: Path,
) -> list[Path]:
    _, plt, _, _ = _matplotlib()
    fig, ax = plt.subplots(figsize=(10.5, 6))
    plotted = False
    for direction, data in model_data.items():
        stats = stats_by_direction[direction]
        group = stats[stats["language"] == data.target_language].sort_values("layer")
        if group.empty:
            continue
        plotted = True
        ax.plot(
            group["layer"], group["posterior_mean"], marker="o", markersize=3,
            linewidth=2.3,
            label=f"{direction}: target {_display_name(data.target_language, language_names)}",
        )
        ax.fill_between(
            group["layer"].to_numpy(dtype=float),
            group["posterior_ci95_low"].to_numpy(dtype=float),
            group["posterior_ci95_high"].to_numpy(dtype=float),
            alpha=0.14,
        )
    if plotted:
        ax.set_ylim(0, 1)
        ax.set_xlabel("Transformer layer")
        ax.set_ylabel("Mean posterior of the requested target language")
        ax.set_title("Target-language posterior: English→Persian vs Persian→English")
        ax.grid(True, alpha=0.25)
        ax.legend()
        fig.tight_layout()
        paths = _save_figure(fig, out_dir / "direction_target_posterior_comparison")
    else:
        paths = []
    plt.close(fig)
    return paths


def _plot_cross_model_target_comparison(
    all_data: dict[tuple[str, str], DirectionPlotData],
    all_stats: dict[tuple[str, str], pd.DataFrame],
    directions: list[str],
    *,
    language_names: dict[str, str] | None,
    out_dir: Path,
) -> list[Path]:
    _, plt, _, _ = _matplotlib()
    paths: list[Path] = []
    for direction in directions:
        fig, ax = plt.subplots(figsize=(10.5, 6))
        plotted = False
        for (model, selected_direction), data in all_data.items():
            if selected_direction != direction:
                continue
            stats = all_stats[(model, selected_direction)]
            group = stats[stats["language"] == data.target_language].sort_values("layer")
            if group.empty:
                continue
            plotted = True
            ax.plot(
                group["layer"], group["posterior_mean"], marker="o", markersize=3,
                linewidth=2.0, label=f"{model} → {_display_name(data.target_language, language_names)}",
            )
            ax.fill_between(
                group["layer"].to_numpy(dtype=float),
                group["posterior_ci95_low"].to_numpy(dtype=float),
                group["posterior_ci95_high"].to_numpy(dtype=float), alpha=0.10,
            )
        if plotted:
            ax.set_ylim(0, 1)
            ax.set_xlabel("Transformer layer")
            ax.set_ylabel("Mean posterior of the requested target language")
            ax.set_title(f"Target-language posterior across models — {direction}")
            ax.grid(True, alpha=0.25)
            ax.legend()
            fig.tight_layout()
            paths.extend(_save_figure(fig, out_dir / f"target_posterior_across_models_{direction}"))
        plt.close(fig)
    return paths


def _plot_target_candidate_ratios(
    data: DirectionPlotData,
    *,
    languages: list[str],
    language_names: dict[str, str] | None,
    out_dir: Path,
) -> list[Path]:
    """Plot target-vs-candidate ratios on sample-averaged posterior rows."""
    _, plt, _, PercentFormatter = _matplotlib()
    posterior_columns = [f"{POSTERIOR_PREFIX}{language}" for language in languages]
    target_column = f"{POSTERIOR_PREFIX}{data.target_language}"
    rows: list[dict[str, Any]] = []
    for layer, group in data.summary.groupby("layer", sort=True):
        target_values = group[target_column].to_numpy(dtype=np.float64)
        for language in languages:
            if language == data.target_language:
                continue
            candidate_values = group[f"{POSTERIOR_PREFIX}{language}"].to_numpy(dtype=np.float64)
            valid = np.isfinite(target_values) & np.isfinite(candidate_values) & (
                (target_values != 0) | (candidate_values != 0)
            )
            target = target_values[valid]
            candidate = candidate_values[valid]
            ratio = np.divide(
                target,
                candidate,
                out=np.full(target.shape, np.inf, dtype=np.float64),
                where=candidate != 0,
            )
            less = int(np.count_nonzero(ratio < 1))
            equal = int(np.count_nonzero(ratio == 1))
            greater = int(np.count_nonzero(ratio > 1))
            denominator = int(ratio.size)
            rows.append({
                "model": data.model,
                "direction": data.direction,
                "layer": int(layer),
                "target_language": data.target_language,
                "candidate_language": language,
                "valid_sample_rows": denominator,
                "ratio_below_1_count": less,
                "ratio_equal_1_count": equal,
                "ratio_above_1_count": greater,
                "ratio_below_1_share": less / denominator if denominator else np.nan,
                "ratio_equal_1_share": equal / denominator if denominator else np.nan,
                "ratio_above_1_share": greater / denominator if denominator else np.nan,
            })
    ratio_frame = pd.DataFrame(rows)
    ratio_frame.to_csv(out_dir / "target_vs_candidate_ratio_metrics.csv", index=False, encoding="utf-8-sig")
    if ratio_frame.empty:
        return []
    matrix = (
        ratio_frame.pivot(index="candidate_language", columns="layer", values="ratio_below_1_share")
        .reindex([language for language in languages if language != data.target_language])
    )
    fig, ax = plt.subplots(figsize=(max(9, 0.42 * matrix.shape[1]), max(5.5, 0.34 * len(matrix))))
    image = ax.imshow(matrix.to_numpy(dtype=float), aspect="auto", interpolation="nearest", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(matrix.columns)))
    ax.set_xticklabels(matrix.columns.astype(int))
    ax.set_yticks(np.arange(len(matrix.index)))
    ax.set_yticklabels([_display_name(lang, language_names) for lang in matrix.index])
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Candidate language")
    ax.set_title(
        f"Sample-level target/candidate posterior ratio < 1 — {data.model} / {data.direction}\n"
        f"Target language: {_display_name(data.target_language, language_names)}"
    )
    colorbar = fig.colorbar(image, ax=ax, pad=0.02, format=PercentFormatter(1))
    colorbar.set_label("Share of sample-layer rows where target posterior is lower")
    fig.tight_layout()
    paths = _save_figure(fig, out_dir / "target_vs_candidate_ratio_below_1_heatmap")
    plt.close(fig)
    return paths


def _plot_source_language_confusion_and_nmi(
    model_data: dict[str, DirectionPlotData],
    *,
    languages: list[str],
    language_names: dict[str, str] | None,
    out_dir: Path,
) -> list[Path]:
    """Summarize sample-level source-language/predicted-language association."""
    from sklearn.metrics import normalized_mutual_info_score

    _, plt, _, PercentFormatter = _matplotlib()
    if not model_data:
        return []
    frames = [data.summary for data in model_data.values()]
    combined = pd.concat(frames, ignore_index=True)
    source_languages = list(dict.fromkeys(
        data.source_language for data in model_data.values()
    ))
    posterior_columns = [f"{POSTERIOR_PREFIX}{language}" for language in languages]
    rows: list[dict[str, Any]] = []
    nmi_rows: list[dict[str, Any]] = []
    pooled_counts = np.zeros((len(source_languages), len(languages)), dtype=np.int64)

    for layer, group in combined.groupby("layer", sort=True):
        values = group[posterior_columns].to_numpy(dtype=np.float64)
        predicted_indices = np.nanargmax(values, axis=1)
        source_values = group["source_language"].astype(str).to_numpy()
        for source_index, source_language in enumerate(source_languages):
            selected = source_values == source_language
            counts = np.bincount(predicted_indices[selected], minlength=len(languages))
            pooled_counts[source_index] += counts
            total = int(counts.sum())
            for language_index, predicted_language in enumerate(languages):
                rows.append({
                    "model": next(iter(model_data.values())).model,
                    "layer": int(layer),
                    "source_language": source_language,
                    "predicted_language": predicted_language,
                    "sample_count": int(counts[language_index]),
                    "source_layer_total": total,
                    "row_share": float(counts[language_index] / total) if total else np.nan,
                })
        nmi = float(normalized_mutual_info_score(source_values, predicted_indices))
        nmi_rows.append({
            "model": next(iter(model_data.values())).model,
            "layer": int(layer),
            "nmi_source_vs_predicted_language": nmi,
            "n_sample_layer_rows": int(len(group)),
        })

    confusion = pd.DataFrame(rows)
    confusion.to_csv(out_dir / "source_language_confusion_metrics.csv", index=False, encoding="utf-8-sig")
    pooled_totals = pooled_counts.sum(axis=1, keepdims=True)
    pooled_rates = np.divide(
        pooled_counts, pooled_totals, out=np.zeros_like(pooled_counts, dtype=np.float64), where=pooled_totals > 0,
    )
    fig, ax = plt.subplots(figsize=(max(10, 0.48 * len(languages)), max(3.8, 1.3 * len(source_languages))))
    image = ax.imshow(pooled_rates, aspect="auto", interpolation="nearest", vmin=0, vmax=1)
    ax.set_xticks(np.arange(len(languages)))
    ax.set_xticklabels([_display_name(language, language_names) for language in languages], rotation=45, ha="right")
    ax.set_yticks(np.arange(len(source_languages)))
    ax.set_yticklabels([_display_name(language, language_names) for language in source_languages])
    ax.set_xlabel("Predicted GMM language (sample-level posterior argmax)")
    ax.set_ylabel("Source Aya language")
    ax.set_title("Source-language confusion across translation directions (pooled layers)")
    colorbar = fig.colorbar(image, ax=ax, pad=0.02, format=PercentFormatter(1))
    colorbar.set_label("Share within each source language")
    fig.tight_layout()
    plot_paths = _save_figure(fig, out_dir / "source_language_confusion_matrix")
    plt.close(fig)

    nmi_frame = pd.DataFrame(nmi_rows)
    nmi_frame.to_csv(out_dir / "source_language_nmi_by_layer.csv", index=False, encoding="utf-8-sig")
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(
        nmi_frame["layer"], nmi_frame["nmi_source_vs_predicted_language"],
        marker="o", linewidth=2.1,
    )
    ax.set_ylim(0, 1)
    ax.set_xlabel("Transformer layer")
    ax.set_ylabel("Normalized mutual information")
    ax.set_title("Source language vs predicted GMM language — sample-level NMI")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    plot_paths.extend(_save_figure(fig, out_dir / "source_language_nmi_by_layer"))
    plt.close(fig)
    return plot_paths


def _plot_generation_coverage(
    output_stats: pd.DataFrame,
    out_dir: Path,
) -> list[Path]:
    _, plt, _, _ = _matplotlib()
    if output_stats.empty:
        return []
    labels = [f"{row.model}\n{row.direction}" for row in output_stats.itertuples(index=False)]
    x = np.arange(len(labels))
    available = output_stats["source_partition_rows_available"].to_numpy(dtype=float)
    generated = output_stats["generated_outputs"].to_numpy(dtype=float)
    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 1.25), 5.8))
    width = 0.38
    ax.bar(x - width / 2, available, width, label="Usable source rows")
    ax.bar(x + width / 2, generated, width, label="Generated outputs")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Number of rows")
    ax.set_title("Generation coverage by model and direction")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    paths = _save_figure(fig, out_dir / "generation_coverage")
    plt.close(fig)
    return paths


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    """Render a small Markdown table without requiring the optional tabulate package."""
    def cell(value: Any) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = [
        "| " + " | ".join(cell(row[column]) for column in columns) + " |"
        for _, row in frame[columns].iterrows()
    ]
    return "\n".join([header, rule, *rows])


def _write_markdown_report(
    output_path: Path,
    output_stats: pd.DataFrame,
    final_layer_stats: pd.DataFrame,
) -> None:
    lines = [
        "# English–Persian translation-direction analysis",
        "",
        "This report contains descriptive generation counts and GMM posterior summaries. "
        "Posterior values are model-state diagnostics, not translation-quality scores.",
        "",
        "## Generation summary",
        "",
    ]
    if output_stats.empty:
        lines.append("No generated-output summaries were available.")
    else:
        cols = [
            "model", "direction", "source_partition_rows_available", "generated_outputs",
            "outputs_with_text", "empty_output_rate", "mean_generated_tokens",
            "median_generated_tokens", "analyzed_tokens",
        ]
        lines.append(_markdown_table(output_stats, cols))
    lines.extend(["", "## Final-layer posterior summary", ""])
    if final_layer_stats.empty:
        lines.append("No final-layer posterior summaries were available.")
    else:
        lines.append(_markdown_table(final_layer_stats, list(final_layer_stats.columns)))
    lines.extend([
        "",
        "## Interpretation notes",
        "",
        "- The posterior heatmaps and curves average per-sample token posteriors, so each Aya sample contributes one row per layer.",
        "- Argmax-share plots show the fraction of samples whose mean posterior is highest for a given GMM language.",
        "- The source/target curves highlight whether the requested target-language posterior rises across model layers.",
        "- These plots do not determine whether the generated translation is semantically correct or fluent; that needs a separate quality evaluation.",
        "",
    ])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def plot_translation_results(
    results_dir: str | Path,
    output_dir: str | Path,
    *,
    models: list[str],
    directions: list[str],
    languages: list[str],
    language_names: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Generate every translation-specific figure and summary table on CPU."""
    results_dir = Path(results_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    all_data: dict[tuple[str, str], DirectionPlotData] = {}
    all_stats: dict[tuple[str, str], pd.DataFrame] = {}
    output_stat_rows: list[dict[str, Any]] = []
    plot_paths: list[Path] = []

    for model in models:
        model_data: dict[str, DirectionPlotData] = {}
        model_stats: dict[str, pd.DataFrame] = {}
        for direction in directions:
            data = load_direction_data(
                results_dir, model=model, direction=direction, languages=languages,
            )
            stats = _language_stats(data, languages)
            model_data[direction] = data
            model_stats[direction] = stats
            all_data[(model, direction)] = data
            all_stats[(model, direction)] = stats
            output_stat_rows.append(_output_statistics(data))

            direction_out = output_dir / model / direction / "figures"
            direction_out.mkdir(parents=True, exist_ok=True)
            stats.to_csv(direction_out / "layer_language_metrics.csv", index=False, encoding="utf-8-sig")
            plot_paths.extend(_plot_posterior_heatmap(
                stats, data=data, languages=languages, language_names=language_names, out_dir=direction_out,
            ))
            plot_paths.extend(_plot_all_language_curves(
                stats, data=data, languages=languages, language_names=language_names, out_dir=direction_out,
            ))
            plot_paths.extend(_plot_source_target_curves(
                stats, data=data, language_names=language_names, out_dir=direction_out,
            ))
            plot_paths.extend(_plot_target_dominance(
                stats, data=data, language_names=language_names, out_dir=direction_out,
            ))
            plot_paths.extend(_plot_argmax_stack(
                stats, data=data, languages=languages, language_names=language_names, out_dir=direction_out,
            ))
            plot_paths.extend(_plot_final_layer(
                stats, data=data, languages=languages, language_names=language_names, out_dir=direction_out,
            ))
            plot_paths.extend(_plot_output_lengths(data, direction_out))
            plot_paths.extend(_plot_target_candidate_ratios(
                data, languages=languages, language_names=language_names, out_dir=direction_out,
            ))

        if len(model_data) >= 2:
            model_figures = output_dir / model / "figures"
            plot_paths.extend(_plot_direction_comparison(
                model_data, model_stats, language_names=language_names,
                out_dir=model_figures,
            ))
            plot_paths.extend(_plot_source_language_confusion_and_nmi(
                model_data, languages=languages, language_names=language_names,
                out_dir=model_figures,
            ))

    output_stats = pd.DataFrame(output_stat_rows)
    output_stats.to_csv(output_dir / "generation_statistics.csv", index=False, encoding="utf-8-sig")

    if len({model for model, _ in all_data}) > 1:
        plot_paths.extend(_plot_cross_model_target_comparison(
            all_data, all_stats, directions,
            language_names=language_names, out_dir=output_dir / "all_models" / "figures",
        ))
    plot_paths.extend(_plot_generation_coverage(output_stats, output_dir / "all_models" / "figures"))

    final_rows: list[dict[str, Any]] = []
    for (model, direction), data in all_data.items():
        stats = all_stats[(model, direction)]
        final_layer = int(stats["layer"].max())
        final = stats[stats["layer"] == final_layer]
        by_language = final.set_index("language")
        target = by_language.loc[data.target_language]
        source = by_language.loc[data.source_language]
        final_rows.append({
            "model": model,
            "direction": direction,
            "final_layer": final_layer,
            "n_samples": int(target["n_samples"]),
            "source_language": data.source_language,
            "target_language": data.target_language,
            "source_posterior_mean": float(source["posterior_mean"]),
            "target_posterior_mean": float(target["posterior_mean"]),
            "target_minus_source_posterior": float(target["posterior_mean"] - source["posterior_mean"]),
            "target_argmax_share": float(target["argmax_share"]),
            "source_argmax_share": float(source["argmax_share"]),
        })
    final_layer_stats = pd.DataFrame(final_rows)
    final_layer_stats.to_csv(output_dir / "final_layer_summary.csv", index=False, encoding="utf-8-sig")
    _write_markdown_report(output_dir / "translation_analysis_report.md", output_stats, final_layer_stats)

    return {
        "models": models,
        "directions": directions,
        "num_direction_runs": len(all_data),
        "num_plot_files": len(plot_paths),
        "plot_files": [str(path) for path in plot_paths],
        "output_dir": str(output_dir.resolve()),
        "generation_statistics": str((output_dir / "generation_statistics.csv").resolve()),
        "final_layer_summary": str((output_dir / "final_layer_summary.csv").resolve()),
        "report": str((output_dir / "translation_analysis_report.md").resolve()),
    }
