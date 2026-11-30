"""Shared CPU input and output handling for reports on saved token scores."""
from __future__ import annotations

import argparse
import warnings
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Iterator

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .affinity import _partition_batches, _posterior_matrix, _score_columns
from .config import load_config


_TOKEN_DIRS = {"prompt": "prompt_token_posteriors", "generated": "token_posteriors"}


@dataclass(frozen=True)
class TokenReportOptions:
    models: list[str]
    candidates: list[str]
    phases: tuple[str, ...]
    layers: frozenset[int] | None
    results_dir: Path
    output_dir: Path
    config: dict[str, Any]


def parse_report_args(
    description: str, *, default_phase: str | None = "both", default_models: tuple[str, ...] = (),
) -> TokenReportOptions:
    parser = argparse.ArgumentParser(description=description)
    root = Path(__file__).resolve().parents[1]
    parser.add_argument("--config", type=Path, default=root / "configs" / "config.yaml")
    parser.add_argument("--results-dir", type=Path, help="Directory containing the saved model results.")
    parser.add_argument("--output-dir", type=Path, help="Root directory for reports. Defaults to the results directory.")
    model_default = ", ".join(default_models) if default_models else "the enabled models"
    parser.add_argument("--models", nargs="+", help=f"Model keys to analyze. Defaults to {model_default}.")
    parser.add_argument("--layers", nargs="+", type=int, help="Transformer layer IDs to analyze. Defaults to all transformer layers.")
    if default_phase == "both":
        parser.add_argument("--phase", choices=["both", *_TOKEN_DIRS], default=default_phase)
    args = parser.parse_args()

    try:
        cfg = load_config(args.config)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    models = args.models or list(default_models) or [
        model for model, spec in cfg["models"].items() if spec.get("enabled", False)
    ]
    unknown = set(models).difference(cfg["models"])
    if unknown:
        parser.error(f"Unknown model keys: {', '.join(sorted(unknown))}")
    if len(models) != len(set(models)):
        parser.error("Select each model only once.")
    layers = None
    if args.layers is not None:
        layers = frozenset(args.layers)
        if min(layers) < 1 or len(layers) != len(args.layers):
            parser.error("--layers requires unique positive transformer layer IDs.")
    phase = getattr(args, "phase", default_phase or "generated")
    results_dir = args.results_dir or (
        Path(cfg["_repo_root"]) / cfg["outputs"]["root_dir"] / cfg["outputs"]["result_dir"]
    )
    return TokenReportOptions(
        models, cfg["languages"], tuple(_TOKEN_DIRS) if phase == "both" else (phase,),
        layers, results_dir, args.output_dir or results_dir, cfg,
    )


def iter_token_batches(
    model_dir: Path,
    *,
    model: str,
    candidates: list[str],
    phase: str,
    layers: frozenset[int] | None = None,
    extra_columns: tuple[str, ...] = (),
    batch_size: int = 65536,
    include_log_scores: bool = False,
) -> Iterator[tuple[int, np.ndarray, np.ndarray, pa.RecordBatch]]:
    """Stream projected scores and require complete source coverage at the selected layers."""
    score_columns = _score_columns(candidates, batch_size)
    directory = model_dir / _TOKEN_DIRS[phase]
    paths = [directory / f"{language}.parquet" for language in candidates]
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {phase} posterior files for {model}: {', '.join(missing)}")

    expected = layers
    selected = sorted(layers) if layers is not None else None
    warned_legacy = False
    for source_index, (language, path) in enumerate(zip(candidates, paths)):
        fields = extra_columns
        if include_log_scores:
            with pq.ParquetFile(path) as source:
                present = {name for name in source.schema_arrow.names if name.startswith("logP_")}
            expected_logs = {f"logP_{candidate}" for candidate in candidates}
            if present and present != expected_logs:
                raise ValueError(f"{path} has an incomplete or different log-probability candidate pool")
            if present:
                fields = (*fields, *(f"logP_{candidate}" for candidate in candidates))
            elif not warned_legacy:
                warnings.warn(
                    f"{path} has no logP_* scores. Zero/zero ratios remain undefined. "
                    "Replay saved outputs to recover stable log scores.", RuntimeWarning,
                )
                warned_legacy = True
        observed = set()
        for batch in _partition_batches(
            path, model, language, score_columns, batch_size,
            continuation=False, extra_columns=fields,
        ):
            layer_ids = batch.column("layer").to_numpy()
            keep = layer_ids > 0 if selected is None else np.isin(layer_ids, selected)
            if not keep.any():
                continue
            if not keep.all():
                batch = batch.filter(pa.array(keep))
                layer_ids = layer_ids[keep]
            observed.update(np.unique(layer_ids).tolist())
            yield source_index, layer_ids, _posterior_matrix(batch, score_columns, path), batch

        if not observed:
            raise ValueError(f"{path} has no scored tokens for the selected transformer layers")
        if expected is None:
            if sorted(observed) != list(range(1, len(observed) + 1)):
                raise ValueError(f"{path} must have contiguous transformer layers starting at 1 (found {sorted(observed)})")
            expected = frozenset(observed)
        elif observed != expected:
            raise ValueError(
                f"{path} has different transformer layer coverage "
                f"(missing {sorted(expected - observed)}, extra {sorted(observed - expected)})"
            )


def posterior_ratios(scores: np.ndarray, source_index: int) -> np.ndarray:
    """Return P(source)/P(candidate) in candidate order with the source column omitted."""
    foreign = np.concatenate((scores[:, :source_index], scores[:, source_index + 1:]), axis=1)
    np.abs(foreign, out=foreign)  # Treat either floating-point zero as a positive zero denominator.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore", under="ignore"):
        return np.divide(scores[:, source_index, None], foreign, dtype=np.float64)


def token_log_ratios(scores: np.ndarray, source_index: int, batch: pa.RecordBatch, candidates: list[str]) -> np.ndarray:
    """Use saved log probabilities, retaining legacy undefined values when logs are absent."""
    names = [f"logP_{candidate}" for candidate in candidates]
    if all(name in batch.schema.names for name in names):
        logs = np.column_stack([batch.column(name).to_numpy() for name in names]).astype(np.float64)
        if not np.isfinite(logs).all() or np.any(logs > 1e-5):
            raise ValueError("logP_* columns must contain finite, non-positive log probabilities")
        if not np.allclose(np.exp(logs), scores, rtol=1e-4, atol=1e-7):
            raise ValueError("logP_* columns do not match the saved P_* probabilities")
        foreign = np.concatenate((logs[:, :source_index], logs[:, source_index + 1:]), axis=1)
        return logs[:, source_index, None] - foreign
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(posterior_ratios(scores, source_index))


@contextmanager
def atomic_report_path(path: Path) -> Iterator[Path]:
    """Publish a report file only after its writer completes."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent, prefix=f".{path.stem}.") as directory:
        temporary_path = Path(directory) / path.name
        yield temporary_path
        temporary_path.replace(path)
