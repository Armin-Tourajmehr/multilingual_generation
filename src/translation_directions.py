"""Bidirectional English/Persian generation with the repository's PCA/GMM space.

This module deliberately reuses the existing Wikipedia -> GPU PCA -> Aya GMM
fitters. Translation prompts are an analysis subset only; they never alter the
reference PCA or the all-language Aya GMM training data.
"""
from __future__ import annotations

import gc
import json
from copy import deepcopy
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm


POSTERIOR_PREFIX = "P_"


def build_augmented_prompt(source_text: str, instruction: str) -> str:
    """Add a target-language instruction before the original Aya prompt.

    Putting the instruction first protects it from right-side input truncation
    when a long Aya prompt reaches the model's max_input_tokens limit.
    """
    source_text = str(source_text).strip()
    instruction = str(instruction).strip()
    if not source_text:
        raise ValueError("Aya source prompt must not be empty.")
    if not instruction:
        raise ValueError("Target-language instruction must not be empty.")
    return f"{instruction}\n\n{source_text}"


def configured_directions(cfg: dict[str, Any]) -> list[dict[str, str]]:
    """Return validated source->target directions in config order."""
    section = cfg.get("translation_directions", {})
    directions = section.get("directions", [])
    if not isinstance(directions, list) or not directions:
        raise ValueError("translation_directions.directions must be a non-empty list.")

    output: list[dict[str, str]] = []
    seen: set[str] = set()
    for index, direction in enumerate(directions):
        if not isinstance(direction, dict):
            raise ValueError(f"translation_directions.directions[{index}] must be a mapping.")
        name = str(direction.get("name", "")).strip()
        source = str(direction.get("source_language", "")).strip()
        target = str(direction.get("target_language", "")).strip()
        instruction = str(direction.get("instruction", "")).strip()
        if not all((name, source, target, instruction)):
            raise ValueError(
                f"Direction {index} needs name, source_language, target_language and instruction."
            )
        if name in seen:
            raise ValueError(f"Duplicate translation direction name: {name}")
        if source not in cfg["languages"] or target not in cfg["languages"]:
            raise ValueError(
                f"Direction {name} uses language codes outside the configured GMM: {source}->{target}."
            )
        if source == target:
            raise ValueError(f"Direction {name} must use different source and target languages.")
        seen.add(name)
        output.append({
            "name": name,
            "source_language": source,
            "target_language": target,
            "instruction": instruction,
        })

    expected_pairs = {("en", "fa"), ("fa", "en")}
    actual_pairs = [(item["source_language"], item["target_language"]) for item in output]
    if len(actual_pairs) != 2 or set(actual_pairs) != expected_pairs:
        raise ValueError(
            "This module is intentionally limited to exactly two directions: en->fa and fa->en. "
            f"Configured pairs were {actual_pairs}."
        )
    return output


def _load_source_rows(
    cfg: dict[str, Any],
    source_language: str,
    sample_limit: int | None,
    seed: int,
) -> tuple[pd.DataFrame, int]:
    """Load every usable row from one Aya CSV for generation.

    This intentionally does NOT call ``iter_aya_batches`` or the common
    ``_load_aya_language`` path: those functions apply
    ``data.max_samples_per_language`` for the existing all-language GMM fit.
    The translation-generation experiment must instead cover the complete
    prepared source partitions (e.g. all rows in en.csv and fa.csv).

    ``sample_limit`` is an optional explicit generation-only cap. ``None``
    means all usable rows from the CSV.
    """
    root = Path(cfg["data"]["root_dir"])
    if not root.is_absolute():
        root = Path(cfg.get("_repo_root", Path.cwd())) / root
    path = root / f"{source_language}.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Missing Aya source partition for {source_language}: {path}. "
            "Run scripts/prepare_aya.py first."
        )

    input_column = str(cfg["data"]["input_column"])
    sample_id_column = str(cfg["data"]["sample_id_column"])
    target_column = str(cfg["data"].get("target_column", "targets"))
    header = pd.read_csv(path, nrows=0).columns
    missing = {input_column, sample_id_column} - set(header)
    if missing:
        raise RuntimeError(f"Aya partition {path} is missing required columns: {sorted(missing)}")
    usecols = [input_column, sample_id_column]
    if target_column in header:
        usecols.append(target_column)
    frame = pd.read_csv(path, usecols=usecols)

    # Keep every usable prompt and its original sample ID/reference target.
    frame = frame[frame[input_column].notna() & frame[sample_id_column].notna()].copy()
    frame[input_column] = frame[input_column].astype(str).str.strip()
    frame = frame[frame[input_column].ne("")].copy()
    if frame[sample_id_column].duplicated().any():
        raise RuntimeError(f"Aya partition {path} contains duplicate sample IDs.")
    available_count = len(frame)
    if available_count == 0:
        raise RuntimeError(f"Aya partition {path} contains no usable prompts.")

    if sample_limit is not None:
        sample_limit = int(sample_limit)
        if sample_limit <= 0:
            raise ValueError("samples_per_direction must be a positive integer or null (all rows).")
        if sample_limit < available_count:
            frame = frame.sample(n=sample_limit, random_state=int(seed))

    return frame.reset_index(drop=True), available_count


def _posterior_schema(languages: list[str]):
    import pyarrow as pa

    fields = [
        pa.field("model", pa.string()),
        pa.field("input_language", pa.string()),
        pa.field("direction", pa.string()),
        pa.field("source_language", pa.string()),
        pa.field("target_language", pa.string()),
        pa.field("sample_id", pa.string()),
        pa.field("sequence_position", pa.int64()),
        pa.field("token_position", pa.int64()),
        pa.field("token_id", pa.int64()),
        pa.field("token_text", pa.string()),
        pa.field("char_start", pa.int64()),
        pa.field("char_end", pa.int64()),
        pa.field("word_text", pa.string()),
        pa.field("sentence_id", pa.int64()),
        pa.field("word_id", pa.int64()),
        pa.field("upos", pa.string()),
        pa.field("xpos", pa.string()),
        pa.field("feats", pa.string()),
        pa.field("pos_status", pa.string()),
        pa.field("layer", pa.int64()),
    ]
    fields.extend(pa.field(f"{POSTERIOR_PREFIX}{language}", pa.float32()) for language in languages)
    return pa.schema(fields)


def _write_token_posteriors(
    writer: Any,
    *,
    model_name: str,
    direction: dict[str, str],
    sample_ids: list[Any],
    generated_ids: list[list[int]],
    generated_texts: list[str],
    offsets: list[list[tuple[int, int]]],
    token_annotations: list[list[dict[str, Any]]],
    token_refs: list[tuple[int, int]],
    posteriors: np.ndarray,
    languages: list[str],
) -> None:
    """Append one batch of token/layer posteriors as typed Arrow data."""
    import pyarrow as pa

    if not token_refs:
        return
    n_layers = int(posteriors.shape[0])
    for layer in range(n_layers):
        columns: dict[str, list[Any]] = {
            "model": [],
            "input_language": [],
            "direction": [],
            "source_language": [],
            "target_language": [],
            "sample_id": [],
            "sequence_position": [],
            "token_position": [],
            "token_id": [],
            "token_text": [],
            "char_start": [],
            "char_end": [],
            "word_text": [],
            "sentence_id": [],
            "word_id": [],
            "upos": [],
            "xpos": [],
            "feats": [],
            "pos_status": [],
            "layer": [],
        }
        for language in languages:
            columns[f"{POSTERIOR_PREFIX}{language}"] = []

        for token_index, (sample_index, token_position) in enumerate(token_refs):
            token_id = int(generated_ids[sample_index][token_position])
            start, end = offsets[sample_index][token_position]
            text = generated_texts[sample_index]
            valid_span = 0 <= int(start) < int(end) <= len(text)
            token_text = text[int(start):int(end)] if valid_span else ""
            columns["model"].append(model_name)
            columns["input_language"].append(direction["source_language"])
            columns["direction"].append(direction["name"])
            columns["source_language"].append(direction["source_language"])
            columns["target_language"].append(direction["target_language"])
            columns["sample_id"].append(str(sample_ids[sample_index]))
            columns["sequence_position"].append(int(token_position))
            columns["token_position"].append(int(token_position))
            columns["token_id"].append(token_id)
            columns["token_text"].append(token_text)
            columns["char_start"].append(int(start) if valid_span else 0)
            columns["char_end"].append(int(end) if valid_span else 0)
            annotation = token_annotations[sample_index][token_position]
            for name in ("word_text", "sentence_id", "word_id", "upos", "xpos", "feats", "pos_status"):
                columns[name].append(annotation.get(name))
            columns["layer"].append(layer)
            for lang_index, language in enumerate(languages):
                columns[f"{POSTERIOR_PREFIX}{language}"].append(
                    float(posteriors[layer, token_index, lang_index])
                )

        table = pa.Table.from_pydict(columns, schema=_posterior_schema(languages))
        writer.write_table(table)


def _analyze_direction(
    cfg: dict[str, Any],
    loaded,
    pcas,
    gmms,
    direction: dict[str, str],
    output_dir: Path,
    analysis_root: Path,
    gmm_sample_counts: dict[str, int],
) -> dict[str, Any]:
    """Generate one direction and save it in both native and original-report layouts."""
    import os
    import shutil
    import pyarrow as pa

    from .lexical import StanzaTagger, align_pos_to_token
    from .modeling import generate_batch, replay_prompt_and_continuation
    from .pipeline import PartitionWriter, _batch_posteriors, _columnar_table
    from .token_alignment import align_generated_token_offsets, tokenizer_special_ids

    section = cfg["translation_directions"]
    seed = int(section.get("sampling_seed", cfg["project"].get("seed", 42)))
    sample_limit_value = section.get("samples_per_direction")
    sample_limit = None if sample_limit_value is None else int(sample_limit_value)
    frame, available_source_rows = _load_source_rows(
        cfg,
        direction["source_language"],
        sample_limit,
        seed + (0 if direction["name"] == "en_to_fa" else 1),
    )

    input_column = str(cfg["data"]["input_column"])
    sample_id_column = str(cfg["data"]["sample_id_column"])
    target_column = str(cfg["data"].get("target_column", "targets"))
    languages = list(cfg["languages"])
    posterior_columns = [f"{POSTERIOR_PREFIX}{language}" for language in languages]
    batch_size = int(cfg["runtime"].get("generation_batch_size", 1))
    posterior_batch_size = int(cfg["runtime"].get("posterior_batch_size", 512))
    generation_cfg = deepcopy(cfg["generation"])
    generation_cfg.update(section.get("generation_overrides", {}))
    special_ids = tokenizer_special_ids(loaded.tokenizer)

    output_dir.mkdir(parents=True, exist_ok=True)
    analysis_root.mkdir(parents=True, exist_ok=True)
    generated_rows: list[dict[str, Any]] = []
    sample_summary_rows: list[dict[str, Any]] = []
    analyzed_tokens = 0

    # These are the standard repository-compatible partitions. Only en/fa source
    # partitions are written, while every row still contains P_<all 20 GMM languages>.
    source_language = direction["source_language"]
    prompt_writer = PartitionWriter(
        analysis_root / "prompt_token_posteriors" / f"{source_language}.parquet"
    )
    token_writer = PartitionWriter(
        analysis_root / "token_posteriors" / f"{source_language}.parquet"
    )
    sentence_writer = PartitionWriter(
        analysis_root / "sentence_level_posteriors" / f"{source_language}.parquet"
    )
    output_writer = PartitionWriter(
        analysis_root / "generated_outputs" / f"{source_language}.parquet"
    )

    lexical_cfg = dict(cfg.get("lexical_analysis", {}))
    lexical_enabled = bool(lexical_cfg.get("enabled", True))
    lexical_deferred = lexical_enabled and bool(lexical_cfg.get("deferred", False))
    tagger = StanzaTagger(lexical_cfg) if lexical_enabled and not lexical_deferred else None

    try:
        starts = range(0, len(frame), batch_size)
        for start in tqdm(starts, desc=f"{loaded.name} {direction['name']}"):
            chunk = frame.iloc[start:start + batch_size].reset_index(drop=True)
            source_prompts = chunk[input_column].astype(str).tolist()
            augmented_prompts = [
                build_augmented_prompt(text, direction["instruction"])
                for text in source_prompts
            ]
            sample_ids = [str(value) for value in chunk[sample_id_column].tolist()]
            references = (
                chunk[target_column].fillna("").astype(str).tolist()
                if target_column in chunk.columns else [""] * len(chunk)
            )

            generated_ids, generated_texts, _, prompt_token_ids = generate_batch(
                loaded, augmented_prompts, generation_cfg, cfg["runtime"]
            )
            # Replay once so prompt tokens and generated tokens are scored in the
            # same forward pass and the same all-language PCA/GMM reference space.
            hidden_states, left_padding = replay_prompt_and_continuation(
                loaded, prompt_token_ids, generated_ids, cfg["runtime"]
            )
            offsets = align_generated_token_offsets(loaded.tokenizer, generated_ids, generated_texts)

            prompt_rows: list[tuple[int, int, int, int]] = []
            token_refs: list[tuple[int, int]] = []
            token_annotations: list[list[dict[str, Any]]] = []
            tokens_by_sample: list[list[int]] = [[] for _ in generated_ids]
            score_positions: dict[tuple[int, int], int] = {}

            def score_row(sample_index: int, physical_position: int) -> int:
                key = (sample_index, physical_position)
                if key not in score_positions:
                    score_positions[key] = len(score_positions)
                return score_positions[key]

            # Prompt scores include the target-language instruction plus the Aya
            # source prompt. Aya-only reports filter the instruction separately.
            for sample_index, ids in enumerate(prompt_token_ids):
                pad = left_padding[sample_index]
                for token_position, token_id in enumerate(ids):
                    if int(token_id) in special_ids:
                        continue
                    prompt_rows.append((
                        sample_index, token_position, int(token_id),
                        score_row(sample_index, pad + token_position),
                    ))

            # POS tags are assigned with the requested OUTPUT language's tagger.
            for sample_index, (ids, text) in enumerate(zip(generated_ids, generated_texts, strict=True)):
                if tagger is not None and text.strip():
                    words, tag_status = tagger.tag_text(text, direction["target_language"])
                elif lexical_deferred:
                    words, tag_status = [], "deferred"
                elif not lexical_enabled:
                    words, tag_status = [], "disabled"
                else:
                    words, tag_status = [], "empty"

                sample_annotations: list[dict[str, Any]] = []
                for token_position, token_id in enumerate(ids):
                    token_id = int(token_id)
                    start_char, end_char = offsets[sample_index][token_position]
                    valid_span = 0 <= int(start_char) < int(end_char) <= len(text)
                    if valid_span:
                        token_pos = align_pos_to_token(text, int(start_char), int(end_char), words, tag_status)
                    else:
                        token_pos = {
                            "word_text": None, "sentence_id": None, "word_id": None,
                            "upos": None, "xpos": None, "feats": None, "pos_status": tag_status,
                        }
                    sample_annotations.append(token_pos)
                    if token_id in special_ids:
                        continue
                    token_refs.append((sample_index, token_position))
                    tokens_by_sample[sample_index].append(len(token_refs) - 1)
                    pad = left_padding[sample_index]
                    prompt_len = len(prompt_token_ids[sample_index])
                    # Match the main pipeline's post-emission continuation state.
                    score_row(sample_index, pad + prompt_len + token_position)
                token_annotations.append(sample_annotations)

            if score_positions:
                ordered_positions = list(score_positions.keys())
                all_posteriors = _batch_posteriors(
                    hidden_states, pcas, gmms,
                    [sample for sample, _ in ordered_positions],
                    [position for _, position in ordered_positions],
                    posterior_batch_size, len(languages),
                )
            else:
                all_posteriors = np.empty((len(hidden_states), 0, len(languages)), dtype=np.float32)

            if prompt_rows:
                prompt_indices = [row[3] for row in prompt_rows]
                prompt_posteriors = all_posteriors[:, prompt_indices, :]
                prompt_parquet_rows: list[dict[str, Any]] = []
                for layer in range(prompt_posteriors.shape[0]):
                    for row_index, (sample_index, token_position, token_id, _) in enumerate(prompt_rows):
                        prompt_parquet_rows.append({
                            "model": loaded.name,
                            "input_language": source_language,
                            "direction": direction["name"],
                            "target_language": direction["target_language"],
                            "sample_id": sample_ids[sample_index],
                            "sequence_position": token_position,
                            "token_id": token_id,
                            "layer": layer,
                            **{column: float(prompt_posteriors[layer, row_index, col])
                               for col, column in enumerate(posterior_columns)},
                        })
                prompt_writer.write_table(pa.Table.from_pylist(prompt_parquet_rows))

            if token_refs:
                output_indices = [score_positions[
                    (sample_index, left_padding[sample_index] + len(prompt_token_ids[sample_index]) + token_position)
                ] for sample_index, token_position in token_refs]
                output_posteriors = all_posteriors[:, output_indices, :]
                _write_token_posteriors(
                    token_writer,
                    model_name=loaded.name,
                    direction=direction,
                    sample_ids=sample_ids,
                    generated_ids=generated_ids,
                    generated_texts=generated_texts,
                    offsets=offsets,
                    token_annotations=token_annotations,
                    token_refs=token_refs,
                    posteriors=output_posteriors,
                    languages=languages,
                )
                analyzed_tokens += len(token_refs)

                # The exact per-sample means consumed by Figure 1 (affinity).
                sentence_rows: list[dict[str, Any]] = []
                for sample_index, token_indices in enumerate(tokens_by_sample):
                    count = len(token_indices)
                    for layer in range(output_posteriors.shape[0]):
                        if count:
                            means = output_posteriors[layer, token_indices].mean(axis=0)
                        else:
                            means = np.full(len(languages), np.nan, dtype=np.float32)
                        row = {
                            "model": loaded.name,
                            "input_language": source_language,
                            "direction": direction["name"],
                            "target_language": direction["target_language"],
                            "sample_id": sample_ids[sample_index],
                            "layer": layer,
                            "num_output_tokens": count,
                        }
                        row.update({column: float(means[i]) for i, column in enumerate(posterior_columns)})
                        sentence_rows.append(row)
                        if count:
                            sample_summary_rows.append({
                                "model": loaded.name,
                                "direction": direction["name"],
                                "source_language": source_language,
                                "target_language": direction["target_language"],
                                "sample_id": sample_ids[sample_index],
                                "layer": layer,
                                "num_output_tokens": count,
                                **{column: float(means[i]) for i, column in enumerate(posterior_columns)},
                            })
                sentence_writer.write_table(pa.Table.from_pylist(sentence_rows))
            else:
                output_posteriors = np.empty((len(hidden_states), 0, len(languages)), dtype=np.float32)
                sentence_rows = []
                for sample_index in range(len(sample_ids)):
                    for layer in range(len(hidden_states)):
                        sentence_rows.append({
                            "model": loaded.name, "input_language": source_language,
                            "direction": direction["name"], "target_language": direction["target_language"],
                            "sample_id": sample_ids[sample_index], "layer": layer,
                            "num_output_tokens": 0,
                            **{column: float("nan") for column in posterior_columns},
                        })
                if sentence_rows:
                    sentence_writer.write_table(pa.Table.from_pylist(sentence_rows))

            output_table = _columnar_table({
                "model": [loaded.name] * len(sample_ids),
                "input_language": [source_language] * len(sample_ids),
                "direction": [direction["name"]] * len(sample_ids),
                "target_language": [direction["target_language"]] * len(sample_ids),
                "sample_id": sample_ids,
                "prompt": augmented_prompts,
                "source_prompt": source_prompts,
                "instruction": [direction["instruction"]] * len(sample_ids),
                "generated_text": generated_texts,
                "generated_token_count": [len(ids) for ids in generated_ids],
                "generated_token_ids": generated_ids,
                "prompt_token_ids": prompt_token_ids,
            })
            output_writer.write_table(output_table)

            for i, (source_prompt, augmented_prompt, generated_text) in enumerate(
                zip(source_prompts, augmented_prompts, generated_texts, strict=True)
            ):
                generated_rows.append({
                    "model": loaded.name,
                    "direction": direction["name"],
                    "source_language": source_language,
                    "target_language": direction["target_language"],
                    "sample_id": sample_ids[i],
                    "source_prompt": source_prompt,
                    "prompt_with_instruction": augmented_prompt,
                    "instruction": direction["instruction"],
                    "reference_target": references[i],
                    "generated_text": generated_text,
                    "generated_token_count": len(generated_ids[i]),
                    "analyzed_token_count": len(tokens_by_sample[i]),
                })

            del hidden_states, generated_ids, prompt_token_ids, all_posteriors

    finally:
        for writer in (prompt_writer, token_writer, sentence_writer, output_writer):
            writer.close()
        if tagger is not None:
            tagger.close()

    # Preserve the old per-direction token file path without storing a second
    # multi-hundred-MB copy when hard links are supported by the Kaggle filesystem.
    standard_token_path = analysis_root / "token_posteriors" / f"{source_language}.parquet"
    direction_token_path = output_dir / "token_posteriors.parquet"
    direction_token_path.parent.mkdir(parents=True, exist_ok=True)
    direction_token_path.unlink(missing_ok=True)
    try:
        os.link(standard_token_path, direction_token_path)
    except OSError:
        shutil.copy2(standard_token_path, direction_token_path)

    generated_df = pd.DataFrame(generated_rows)
    generated_df.to_csv(output_dir / "generated_outputs.csv", index=False, encoding="utf-8-sig")
    summary_df = pd.DataFrame(sample_summary_rows)
    summary_df.to_csv(output_dir / "sample_layer_summary.csv", index=False, encoding="utf-8-sig")

    if not summary_df.empty:
        layer_summary = (
            summary_df.groupby("layer", as_index=False)
            .agg(
                n_samples=("sample_id", "nunique"),
                mean_output_tokens=("num_output_tokens", "mean"),
                **{column: (column, "mean") for column in posterior_columns},
            )
        )
        layer_summary.insert(0, "target_language", direction["target_language"])
        layer_summary.insert(0, "source_language", source_language)
        layer_summary.insert(0, "direction", direction["name"])
        layer_summary.insert(0, "model", loaded.name)
    else:
        layer_summary = pd.DataFrame(columns=[
            "model", "direction", "source_language", "target_language", "layer",
            "n_samples", "mean_output_tokens", *posterior_columns,
        ])
    layer_summary.to_csv(output_dir / "layer_summary.csv", index=False, encoding="utf-8-sig")

    metadata = {
        "model": loaded.name,
        "model_name": loaded.spec.get("model_name"),
        "direction": direction["name"],
        "source_language": source_language,
        "target_language": direction["target_language"],
        "instruction": direction["instruction"],
        "source_partition_rows_available": int(available_source_rows),
        "num_samples": len(generated_df),
        "num_generated_tokens": int(generated_df["generated_token_count"].sum()) if not generated_df.empty else 0,
        "num_analyzed_tokens": analyzed_tokens,
        "generation_sample_policy": "all_usable_source_csv_rows" if sample_limit is None else "seeded_random_subset",
        "generation_sample_limit": sample_limit,
        "gmm_languages": languages,
        "gmm_training_sample_counts": {
            language: int(count) for language, count in gmm_sample_counts.items()
        },
        "pca_components": int(cfg["representation"]["pca_dim"]),
        "gmm_components_per_language": int(cfg["representation"]["gmm_components"]),
        "gmm_covariance_type": cfg["representation"]["gmm_covariance_type"],
        "legacy_analysis_root": str(analysis_root),
        "pos_tagger_language": direction["target_language"],
    }
    (output_dir / "run_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return metadata

def rebuild_translation_summaries(results_root: str | Path) -> dict[str, str]:
    """Rebuild cumulative run/count CSVs from completed per-direction metadata.

    This also recovers the mGPT summary when an older multi-model run completed
    mGPT but crashed on a later model before writing the root-level summary.
    Only directions with a finalized run_metadata.json are included.
    """
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    metadata_rows: list[dict[str, Any]] = []
    for model_dir in results_root.iterdir():
        if not model_dir.is_dir():
            continue
        for direction_dir in model_dir.iterdir():
            if not direction_dir.is_dir():
                continue
            metadata_path = direction_dir / "run_metadata.json"
            if not metadata_path.is_file():
                continue
            try:
                metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
                if metadata.get("model") and metadata.get("direction"):
                    metadata_rows.append(metadata)
            except (OSError, ValueError, TypeError) as exc:
                print(f"[WARN] Skipping unreadable run metadata {metadata_path}: {exc}")

    summary_path = results_root / "run_summary.csv"
    new_summary = pd.DataFrame(metadata_rows)
    if summary_path.exists():
        try:
            old_summary = pd.read_csv(summary_path)
            new_summary = pd.concat([old_summary, new_summary], ignore_index=True, sort=False)
        except Exception as exc:
            print(f"[WARN] Could not read existing run_summary.csv ({exc}); rebuilding from direction metadata.")

    if not new_summary.empty and {"model", "direction"}.issubset(new_summary.columns):
        new_summary = new_summary.drop_duplicates(subset=["model", "direction"], keep="last")
        new_summary = new_summary.sort_values(["model", "direction"], kind="stable")
    new_summary.to_csv(summary_path, index=False, encoding="utf-8-sig")

    count_rows: list[dict[str, Any]] = []
    if not new_summary.empty and {"model", "direction"}.issubset(new_summary.columns):
        for model_name, model_rows in new_summary.groupby("model", sort=False):
            indexed = {str(row["direction"]): row for _, row in model_rows.iterrows()}
            en_fa = indexed.get("en_to_fa")
            fa_en = indexed.get("fa_to_en")
            en_fa_available = int(en_fa.get("source_partition_rows_available", 0)) if en_fa is not None else 0
            fa_en_available = int(fa_en.get("source_partition_rows_available", 0)) if fa_en is not None else 0
            en_fa_generated = int(en_fa.get("num_samples", 0)) if en_fa is not None else 0
            fa_en_generated = int(fa_en.get("num_samples", 0)) if fa_en is not None else 0
            count_rows.append({
                "model": model_name,
                "en_to_fa_source_rows_available": en_fa_available,
                "en_to_fa_generated_outputs": en_fa_generated,
                "fa_to_en_source_rows_available": fa_en_available,
                "fa_to_en_generated_outputs": fa_en_generated,
                "total_source_rows_available": en_fa_available + fa_en_available,
                "total_generated_outputs": en_fa_generated + fa_en_generated,
            })
    counts_path = results_root / "generation_counts.csv"
    pd.DataFrame(count_rows).to_csv(counts_path, index=False, encoding="utf-8-sig")
    return {"run_summary": str(summary_path), "generation_counts": str(counts_path)}


def run_translation_directions(
    cfg: dict[str, Any],
    *,
    pca_path: str | Path | None = None,
    force_refit_pca: bool = False,
    force_refit_gmm: bool = False,
    selected_models: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Fit/reuse the original all-language PCA/GMM, then run en<->fa generation."""
    from .data import validate_aya_files
    from .modeling import load_model, release_model
    from .pipeline import load_or_fit_reference_space

    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Enable GPU in Kaggle Notebook settings.")
    section = cfg.get("translation_directions", {})
    if not section or not section.get("enabled", True):
        print("translation_directions is absent or disabled; nothing to run.")
        return []
    directions = configured_directions(cfg)
    repo_root = Path(cfg.get("_repo_root", Path.cwd()))
    output_root = Path(cfg["outputs"]["root_dir"])
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    output_root.mkdir(parents=True, exist_ok=True)

    # The validation and counts below cover every configured language. This is
    # intentionally independent of the two source partitions used for generation.
    validation = validate_aya_files(cfg)
    expected_sample_counts = {
        str(row.language): int(row.num_samples)
        for row in validation.itertuples(index=False)
    }
    pca_default = cfg["runtime"].get("pca_data_path") or (output_root / "pca_data")
    pca_root = Path(pca_path) if pca_path is not None else Path(pca_default)
    if not pca_root.is_absolute():
        pca_root = repo_root / pca_root
    pca_root.mkdir(parents=True, exist_ok=True)
    gmm_root = output_root / cfg["outputs"]["gmm_dir"]
    results_root = output_root / str(section.get("output_dir", "translation_directions"))

    enabled_models = [
        (name, spec) for name, spec in cfg["models"].items() if spec.get("enabled", False)
    ]
    if selected_models:
        requested = set(selected_models)
        unknown = requested - set(cfg["models"])
        disabled = requested - {name for name, _ in enabled_models}
        if unknown:
            raise ValueError(f"Unknown model keys: {sorted(unknown)}")
        if disabled:
            raise ValueError(f"Requested models are disabled in config: {sorted(disabled)}")
        enabled_models = [(name, spec) for name, spec in enabled_models if name in requested]
    if not enabled_models:
        raise RuntimeError("No enabled models selected for translation-direction analysis.")

    all_results: list[dict[str, Any]] = []
    for model_key, model_spec in enabled_models:
        print("\n" + "=" * 88)
        print(f"TRANSLATION-DIRECTION MODEL: {model_key} | {model_spec['model_name']}")
        print("=" * 88)
        model_cfg = deepcopy(cfg)
        model_runtime = dict(cfg["runtime"])
        model_runtime.update(model_spec.get("runtime_overrides", {}))
        model_cfg["runtime"] = model_runtime
        loaded = None
        pcas = None
        gmms = None
        try:
            loaded = load_model(model_key, model_spec, model_runtime)
            print(f"[{model_key}] PCA reference set: Wikipedia / {len(cfg['languages'])} languages")
            pcas, gmms = load_or_fit_reference_space(
                model_cfg,
                loaded,
                pca_root,
                gmm_root,
                expected_sample_counts,
                force_refit_pca=force_refit_pca,
                force_refit_gmm=force_refit_gmm,
            )
            # Reuse the repository's original GMM-centroid Spectral Embedding
            # report for this translation run as well. This visualization is
            # computed from the same all-language GMM reference space.
            if model_cfg.get("spectral_embedding", {}).get("enabled", True):
                from .manifold import save_language_manifold

                manifold_dir = results_root / model_key / "manifold"
                try:
                    save_language_manifold(
                        gmms=gmms,
                        languages=list(model_cfg["languages"]),
                        language_names=model_cfg.get("language_names", {}),
                        output_dir=manifold_dir,
                        cfg=model_cfg,
                        model_name=loaded.name,
                    )
                    print(f"[{model_key}] Wrote all-language Spectral Embedding to {manifold_dir}.")
                except Exception as exc:
                    manifold_dir.mkdir(parents=True, exist_ok=True)
                    (manifold_dir / "error.txt").write_text(
                        f"Spectral Embedding failed: {type(exc).__name__}: {exc}\n",
                        encoding="utf-8",
                    )
                    print(f"[{model_key}] WARNING: Spectral Embedding failed: {exc}")
            for direction in directions:
                direction_dir = results_root / model_key / direction["name"]
                analysis_root = results_root / model_key / "standard_analysis"
                result = _analyze_direction(
                    model_cfg,
                    loaded,
                    pcas,
                    gmms,
                    direction,
                    direction_dir,
                    analysis_root,
                    expected_sample_counts,
                )
                all_results.append(result)
                print(
                    f"[{model_key}/{direction['name']}] "
                    f"samples={result['num_samples']}, "
                    f"analyzed_tokens={result['num_analyzed_tokens']}"
                )
        finally:
            if loaded is not None:
                release_model(loaded)
            del pcas, gmms
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary_paths = rebuild_translation_summaries(results_root)
    print(f"Translation-direction results saved to: {results_root.resolve()}")
    print(f"Run summary: {Path(summary_paths['run_summary']).resolve()}")
    print(f"Generation counts: {Path(summary_paths['generation_counts']).resolve()}")
    try:
        counts = pd.read_csv(summary_paths["generation_counts"])
        for _, row in counts.iterrows():
            print(
                f"[{row['model']}] total generated outputs: "
                f"{int(row['total_generated_outputs']):,} "
                f"(EN prompts: {int(row['en_to_fa_generated_outputs']):,} -> FA; "
                f"FA prompts: {int(row['fa_to_en_generated_outputs']):,} -> EN)"
            )
        if not counts.empty:
            print(
                "TOTAL generated outputs across completed models: "
                f"{int(counts['total_generated_outputs'].sum()):,}"
            )
    except Exception as exc:
        print(f"[WARN] Could not display generation totals: {exc}")
    return all_results
