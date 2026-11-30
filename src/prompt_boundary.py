"""Compare saved prompt EOS boundaries and optional token-type inputs."""
from __future__ import annotations

import csv
import json
from collections import Counter
from pathlib import Path
from typing import Callable

import pyarrow.parquet as pq
import torch

from .modeling import LoadedModel, _precision_context, configure_token_type_ids, token_type_ids_policy


def read_saved_examples(path: Path, model: str, language: str, count: int) -> list[dict]:
    columns = ["model", "input_language", "sample_id", "prompt", "prompt_token_ids", "generated_text"]
    records = []
    seen = set()
    with pq.ParquetFile(path) as source:
        for batch in source.iter_batches(batch_size=count, columns=columns):
            for row in batch.to_pylist():
                if row["model"] != model or row["input_language"] != language:
                    raise ValueError(f"Incorrect model/language labels in {path}")
                key = (type(row["sample_id"]), row["sample_id"])
                if key in seen:
                    raise ValueError(f"Duplicate sample ID {row['sample_id']!r} in {path}")
                seen.add(key)
                ids = row["prompt_token_ids"]
                if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
                    raise ValueError("Saved prompt_token_ids must be non-empty lists of non-negative integers")
                records.append(row)
                if len(records) == count:
                    return records
    if not records:
        raise ValueError(f"No saved examples in {path}")
    return records


def prompt_variants(ids: list[int], eos_id: int | None) -> tuple[tuple[str, list[int]], ...]:
    if eos_id is None or len(ids) < 2 or ids[-1] != eos_id:
        raise ValueError(
            "This comparison requires a non-empty saved prompt ending in the tokenizer's EOS ID. "
            "No token was removed; inspect its saved IDs and tokenizer configuration."
        )
    # Do not re-encode, truncate, add a BOS, or strip any other special tokens.
    return (("saved_prompt", list(ids)), ("without_final_eos", list(ids[:-1])))


def generation_options(generation: dict, *, greedy: bool, max_new_tokens: int | None,
                       min_new_tokens: int | None, pad_id: int) -> dict:
    maximum = generation["max_new_tokens"] if max_new_tokens is None else max_new_tokens
    minimum = generation.get("min_new_tokens") if min_new_tokens is None else min_new_tokens
    if maximum <= 0 or (minimum is not None and not 0 <= minimum <= maximum):
        raise ValueError("Require max_new_tokens > 0 and 0 <= min_new_tokens <= max_new_tokens")
    sample = bool(generation.get("do_sample", True)) and not greedy
    options = dict(max_new_tokens=maximum, min_new_tokens=minimum, do_sample=sample,
                   pad_token_id=pad_id, use_cache=True, return_dict_in_generate=False,
                   output_scores=False)
    if sample:
        options.update(temperature=float(generation.get("temperature", 0.7)),
                       top_p=float(generation.get("top_p", 0.9)))
    return options


@torch.inference_mode()
def diagnose_boundaries(loaded: LoadedModel, examples: list[dict], runtime: dict,
                        options: dict, output_dir: Path, *, seed: int,
                        compare_token_types: bool = False,
                        metadata: dict | None = None, progress: Callable[[str], None] = print) -> dict:
    tokenizer = loaded.tokenizer
    variants = [prompt_variants(row["prompt_token_ids"], tokenizer.eos_token_id) for row in examples]
    input_fields = []
    for example in examples:
        # Validate tokenization before applying the configured model-input
        # policy. The explicit ablation instead retains the raw tokenizer
        # field in its baseline so the old behavior remains testable.
        encoded = tokenizer([example["prompt"]], return_tensors="pt", padding=True,
                            truncation=True, max_length=runtime.get("max_input_tokens") or None)
        if encoded["input_ids"].tolist() != [example["prompt_token_ids"]]:
            raise ValueError(
                "The current tokenizer/config does not reproduce the saved prompt IDs. "
                "Use the original tokenizer and max_input_tokens setting for a controlled comparison."
            )
        if any(value.ndim != 2 or value.shape != encoded["input_ids"].shape for value in encoded.values()):
            raise ValueError("Expected tokenizer inputs to have one value per prompt token")
        if compare_token_types and "token_type_ids" not in encoded:
            raise ValueError(
                "The tokenizer does not emit token_type_ids; there is no token-type input to omit. "
                "Run without --compare-token-types for the EOS-only comparison."
            )
        if not compare_token_types:
            encoded = configure_token_type_ids(loaded, encoded)
        input_fields.append(encoded)
    configured_policy = token_type_ids_policy(loaded.spec)
    type_conditions = ("tokenizer_default", "omitted") if compare_token_types else (f"configured_{configured_policy}",)
    conditions = [
        (f"{name}_without_token_types" if types == "omitted" else name, name, types)
        for name, _ in variants[0] for types in type_conditions
    ]
    effective_eos = getattr(loaded.model.generation_config, "eos_token_id", None)
    eos_ids = {effective_eos} if isinstance(effective_eos, int) else set(effective_eos or ())
    progress(f"Tokenizer BOS/EOS/PAD IDs: {tokenizer.bos_token_id}/{tokenizer.eos_token_id}/"
             f"{tokenizer.pad_token_id}; model generation EOS: {effective_eos}")
    if tokenizer.eos_token_id not in eos_ids:
        progress("WARNING: model generation EOS IDs differ from or omit the tokenizer EOS ID. "
                 "The diagnostic preserves the model generation configuration.")
    details = dict(metadata or {})
    details.update(
        model=loaded.name, model_name=loaded.spec["model_name"], seed=seed,
        runtime=runtime, generation_overrides=options,
        model_generation_config=loaded.model.generation_config.to_dict(),
        tokenizer_special_ids={name: getattr(tokenizer, f"{name}_token_id", None)
                               for name in ("bos", "eos", "pad", "cls", "sep", "unk")},
        tokenizer_special_tokens={name: str(getattr(tokenizer, f"{name}_token", None))
                                  for name in ("bos", "eos", "pad", "cls", "sep", "unk")},
        torch_version=torch.__version__,
        compare_token_types=compare_token_types,
        configured_token_type_ids_policy=configured_policy,
        conditions=[dict(condition=name, prompt_condition=prompt, token_type_condition=types)
                    for name, prompt, types in conditions],
        comparison="Exact saved prompt IDs versus the same IDs with only their final tokenizer EOS removed. "
                   + ("Each prompt is also tested with token_type_ids omitted, preserving every other input. "
                      "The baseline uses the tokenizer-provided field, overriding the configured policy for this ablation. "
                      if compare_token_types else "Token-type inputs follow the configured per-model policy. ")
                   + "One sample at a time; identical per-example seed across conditions. No experiment files are rewritten.",
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    for name in ("metadata.json", "generations.jsonl", "summary.csv"):
        if (output_dir / name).exists():
            raise FileExistsError(f"Choose a new output directory; {output_dir / name} already exists")
    (output_dir / "metadata.json").write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n")
    counts = {name: Counter() for name, _, _ in conditions}
    unk_id = getattr(tokenizer, "unk_token_id", None)
    with (output_dir / "generations.jsonl").open("x", encoding="utf-8") as handle:
        for index, (example, pair, encoded) in enumerate(zip(examples, variants, input_fields)):
            for name, prompt_condition, type_condition in conditions:
                ids = dict(pair)[prompt_condition]
                # Reset before every condition to use the same sampling stream.
                pair_seed = seed + index
                torch.manual_seed(pair_seed)
                if loaded.device.type == "cuda":
                    torch.cuda.manual_seed_all(pair_seed)
                inputs = {key: value[:, :len(ids)].to(loaded.device) for key, value in encoded.items()}
                if type_condition == "omitted":
                    inputs.pop("token_type_ids")
                with _precision_context(loaded.device, runtime):
                    sequences = loaded.model.generate(**inputs, **options)
                if sequences.ndim != 2 or sequences.shape[0] != 1 or not torch.equal(sequences[0, :len(ids)], inputs["input_ids"][0]):
                    raise ValueError("Expected generate() to return one sequence retaining the exact input IDs")
                generated = sequences[0, len(ids):].detach().cpu().tolist()
                text = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                whitespace = sum(char.isspace() for char in text)
                unknown_tokens = sum(token == unk_id for token in generated)
                record = dict(
                    sample_id=example["sample_id"], condition=name, seed=pair_seed,
                    prompt_condition=prompt_condition, token_type_condition=type_condition,
                    prompt=example["prompt"], saved_generated_text=example["generated_text"],
                    input_ids=ids, input_tokens=tokenizer.convert_ids_to_tokens(ids),
                    input_fields={key: value[0].detach().cpu().tolist() for key, value in inputs.items()},
                    input_text=tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                    generated_ids=generated, generated_tokens=tokenizer.convert_ids_to_tokens(generated),
                    generated_text=text,
                    generated_text_with_specials=tokenizer.decode(
                        generated, skip_special_tokens=False, clean_up_tokenization_spaces=False),
                    generated_token_count=len(generated), character_count=len(text),
                    unknown_tokens=unknown_tokens,
                    unknown_token_fraction=unknown_tokens / len(generated) if generated else None,
                    whitespace_characters=whitespace,
                    trailing_whitespace_characters=len(text) - len(text.rstrip()),
                    whitespace_fraction=whitespace / len(text) if text else None,
                    blank_output=not text.strip(),
                    ended_with_configured_eos=bool(generated and generated[-1] in eos_ids),
                )
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                handle.flush()
                bucket = counts[name]
                bucket.update(samples=1, generated_tokens=len(generated), characters=len(text),
                              unknown_tokens=unknown_tokens,
                              whitespace_characters=whitespace, blank_outputs=int(not text.strip()),
                              eos_terminated=int(record["ended_with_configured_eos"]))
                progress(f"[{index + 1}/{len(examples)} sample {example['sample_id']!r} | {name}] "
                         f"{text!r} | {len(generated)} tokens, {unknown_tokens} UNK, "
                         f"{whitespace}/{len(text)} whitespace characters")
    summaries = []
    for name, prompt_condition, type_condition in conditions:
        bucket = counts[name]
        summaries.append(dict(
            condition=name, prompt_condition=prompt_condition, token_type_condition=type_condition, **bucket,
            mean_generated_tokens=bucket["generated_tokens"] / bucket["samples"],
            unknown_token_fraction=(bucket["unknown_tokens"] / bucket["generated_tokens"]
                                    if bucket["generated_tokens"] else None),
            whitespace_character_fraction=(bucket["whitespace_characters"] / bucket["characters"]
                                           if bucket["characters"] else None),
        ))
    with (output_dir / "summary.csv").open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    return dict(output_dir=str(output_dir), summaries=summaries)
