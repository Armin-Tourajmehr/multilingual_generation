"""Identify Aya text positions in archived chat-formatted prompts on CPU."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .token_alignment import render_chat_prompt


_CONTENT_MARKER = "aya_content_39ba9f144ffe"


def _rendered_content(tokenizer, prompt: str, kwargs: dict, prefix: str, suffix: str):
    rendered = render_chat_prompt(tokenizer, prompt, kwargs)
    start = len(prefix)
    end = len(rendered) - len(suffix)
    if (
        end < start or not rendered.startswith(prefix) or not rendered.endswith(suffix)
        or rendered[start:end] not in (prompt, prompt.strip())
    ):
        raise ValueError("Could not locate a single unchanged Aya text span in the rendered chat prompt.")
    return rendered, start, end


class AyaPromptTokenFilter:
    """Load one source-language partition at a time and match rows by saved token position."""

    def __init__(
        self, model_dir: Path, *, model: str, languages: list[str], tokenizer,
        template_kwargs: dict, max_input_tokens: int,
        content_prefix_by_language: dict[str, str] | None = None,
    ):
        if not tokenizer.is_fast:
            raise ValueError("Aya text filtering requires a fast tokenizer with character offsets.")
        self.model_dir = model_dir
        self.model = model
        self.languages = languages
        self.tokenizer = tokenizer
        self.template_kwargs = template_kwargs
        self.max_input_tokens = max_input_tokens
        self.content_prefix_by_language = dict(content_prefix_by_language or {})
        self.source_index = None
        self.kept_rows = 0
        self.total_rows = 0
        template = render_chat_prompt(tokenizer, _CONTENT_MARKER, template_kwargs)
        if template.count(_CONTENT_MARKER) != 1:
            raise ValueError("The chat template must insert the user text once.")
        self.prefix, self.suffix = template.split(_CONTENT_MARKER)

    def _load_partition(self, language: str, source_index: int) -> None:
        path = self.model_dir / "generated_outputs" / f"{language}.parquet"
        columns = ["model", "input_language", "sample_id", "prompt", "prompt_token_ids"]
        with pq.ParquetFile(path) as source:
            missing = set(columns) - set(source.schema_arrow.names)
            if missing:
                raise ValueError(f"{path} is missing required columns {sorted(missing)}.")
            table = source.read(columns=columns).combine_chunks()
        for name, expected in (("model", self.model), ("input_language", language)):
            if pc.unique(table[name]).to_pylist() != [expected]:
                raise ValueError(f"{path} must contain rows for {name}={expected!r}.")
        samples = table["sample_id"].combine_chunks()
        if samples.null_count or len(pc.unique(samples)) != len(samples):
            raise ValueError(f"{path} must have unique, non-null sample IDs.")
        token_lists = table["prompt_token_ids"].combine_chunks()
        if not (pa.types.is_list(token_lists.type) or pa.types.is_large_list(token_lists.type)):
            raise ValueError(f"{path} prompt_token_ids must contain lists of integers.")
        if token_lists.null_count or token_lists.values.null_count or not pa.types.is_integer(token_lists.type.value_type):
            raise ValueError(f"{path} prompt_token_ids must contain lists of non-null integers.")
        self.samples = samples
        self.starts = token_lists.offsets.to_numpy()
        self.ids = token_lists.values.to_numpy()
        self.aya_mask = np.zeros(len(self.ids), dtype=bool)
        prompts = table["prompt"]
        if prompts.null_count or not (pa.types.is_string(prompts.type) or pa.types.is_large_string(prompts.type)):
            raise ValueError(f"{path} must contain non-null Aya prompt strings.")

        for first in range(0, len(samples), 128):
            texts = prompts.slice(first, 128).to_pylist()
            rendered = [
                _rendered_content(self.tokenizer, text, self.template_kwargs, self.prefix, self.suffix)
                for text in texts
            ]
            encoded = self.tokenizer(
                [text for text, _, _ in rendered], truncation=True, max_length=self.max_input_tokens,
                return_offsets_mapping=True,
            )
            for index, ((_, start, end), ids, offsets) in enumerate(
                zip(rendered, encoded["input_ids"], encoded["offset_mapping"], strict=True), start=first,
            ):
                # Translation prompts prepend a target-language instruction to
                # the original Aya content. Exclude that prefix from Aya-only
                # confusion plots while retaining the exact chat-template IDs.
                partition_language = self.languages[source_index]
                start += len(self.content_prefix_by_language.get(partition_language, ""))
                lo, hi = self.starts[index:index + 2]
                if len(offsets) != len(ids) or not np.array_equal(ids, self.ids[lo:hi]):
                    sample_id = samples[index].as_py()
                    raise ValueError(
                        f"{path}, sample {sample_id!r}: tokenized prompt does not match saved IDs. "
                        "Use the original tokenizer snapshot, chat-template arguments, and input token limit."
                    )
                # Exclude tokens whose offsets straddle an Aya/template boundary.
                self.aya_mask[lo:hi] = [start <= a < b <= end for a, b in offsets]

    def __call__(self, source_index: int, batch: pa.RecordBatch) -> np.ndarray:
        language = self.languages[source_index]
        if source_index != self.source_index:
            print(f"[{self.model}] Aligning Aya prompt tokens for {language}.", flush=True)
            self._load_partition(language, source_index)
            self.source_index = source_index

        label = f"[{self.model}/{language}]"
        samples = batch.column("sample_id")
        if samples.type != self.samples.type:
            raise ValueError(f"{label} Sample ID types differ between prompt scores and generated outputs.")
        indices = pc.index_in(samples, value_set=self.samples)
        if indices.null_count:
            raise ValueError(f"{label} Some prompt score sample IDs are missing from generated outputs.")
        indices = indices.to_numpy()
        positions = batch.column("sequence_position")
        token_ids = batch.column("token_id")
        for name, values in (("sequence_position", positions), ("token_id", token_ids)):
            if values.null_count or not pa.types.is_integer(values.type):
                raise ValueError(f"{label} {name} must contain non-null integers.")
        positions = positions.to_numpy()
        starts = self.starts[indices]
        if np.any(positions < 0) or np.any(positions >= self.starts[indices + 1] - starts):
            raise ValueError(f"{label} Prompt score sequence_position is outside the saved prompt.")
        lookup = starts + positions.astype(np.int64, copy=False)
        if not np.array_equal(self.ids[lookup], token_ids.to_numpy()):
            raise ValueError(f"{label} Prompt score token IDs differ from generated outputs.")
        keep = self.aya_mask[lookup]
        self.total_rows += len(keep)
        self.kept_rows += int(np.count_nonzero(keep))
        return keep
