"""Controlled prompt comparisons preserve saved IDs and experiment files."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from src.modeling import LoadedModel
from src.prompt_boundary import diagnose_boundaries, generation_options, read_saved_examples


class Tokenizer:
    bos_token_id = 1
    eos_token_id = 2
    pad_token_id = 0
    unk_token_id = 0
    vocab = {0: "<pad>", 1: "[CLS]", 2: "[SEP]", 5: "مرحبا", 6: " ", 8: "ا", 9: "ب"}

    def __call__(self, texts, **kwargs):
        assert texts == ["اب"]
        return dict(input_ids=torch.tensor([[1, 8, 9, 2]]),
                    attention_mask=torch.tensor([[1, 1, 1, 1]]),
                    token_type_ids=torch.tensor([[0, 0, 0, 0]]))

    def convert_ids_to_tokens(self, ids):
        return [self.vocab[i] for i in ids]

    def decode(self, ids, *, skip_special_tokens, clean_up_tokenization_spaces):
        return "".join(self.vocab[i] for i in ids if not skip_special_tokens or i not in {0, 1, 2})


class Generator:
    def __init__(self):
        self.calls = []
        self.generation_config = SimpleNamespace(eos_token_id=2, to_dict=lambda: {"eos_token_id": 2})

    def generate(self, input_ids, attention_mask, token_type_ids=None, **options):
        self.calls.append((input_ids.tolist(), attention_mask.tolist(),
                           token_type_ids.tolist() if token_type_ids is not None else None,
                           options, torch.rand(1).item()))
        continuation = [6, 6, 6, 2] if input_ids[0, -1].item() == 2 else [5, 2]
        return torch.cat((input_ids, torch.tensor([continuation])), dim=1)


def test_saved_id_comparison_and_whitespace_report_leave_original_files_unchanged():
    with TemporaryDirectory() as directory:
        root = Path(directory)
        path = root / "ar.parquet"
        rows = [dict(model="local", input_language="ar", sample_id=85, prompt="اب",
                     prompt_token_ids=[1, 8, 9, 2], generated_text="old output")]
        pq.write_table(pa.Table.from_pylist(rows), path)
        before = path.read_bytes()
        model = Generator()
        loaded = LoadedModel("local", {"model_name": "/local/checkpoint", "use_token_type_ids": True},
                             Tokenizer(), model, torch.device("cpu"))
        examples = read_saved_examples(path, "local", "ar", 10)
        options = generation_options(dict(max_new_tokens=4, min_new_tokens=0), greedy=True,
                                     max_new_tokens=None, min_new_tokens=None, pad_id=0)
        report = diagnose_boundaries(loaded, examples, {"mixed_precision": "none"}, options,
                                     root / "diagnostic", seed=42, progress=lambda _: None)
        assert model.calls[0][0] == [[1, 8, 9, 2]]
        assert model.calls[1][0] == [[1, 8, 9]]
        assert model.calls[0][1] == [[1, 1, 1, 1]]
        assert model.calls[1][1] == [[1, 1, 1]]
        assert model.calls[0][2] == [[0, 0, 0, 0]]
        assert model.calls[1][2] == [[0, 0, 0]]
        assert model.calls[0][3:] == model.calls[1][3:]  # Settings and random stream match.
        assert report["summaries"][0]["blank_outputs"] == 1
        assert report["summaries"][0]["whitespace_character_fraction"] == 1
        assert report["summaries"][1]["blank_outputs"] == 0
        assert report["summaries"][1]["whitespace_character_fraction"] == 0
        assert path.read_bytes() == before
        assert examples == rows
        with pytest.raises(FileExistsError):
            diagnose_boundaries(loaded, examples, {"mixed_precision": "none"}, options,
                                root / "diagnostic", seed=42)
        assert len(model.calls) == 2


def test_missing_final_eos_is_rejected_before_generation_or_writing():
    model = Generator()
    loaded = LoadedModel("local", {"model_name": "unused"}, Tokenizer(), model, torch.device("cpu"))
    with TemporaryDirectory() as directory:
        output = Path(directory) / "diagnostic"
        with pytest.raises(ValueError, match="ending in the tokenizer's EOS"):
            diagnose_boundaries(loaded, [{"prompt_token_ids": [1, 8, 9]}], {}, {}, output, seed=42)
        assert not output.exists()
        assert not model.calls


def test_changed_tokenizer_is_rejected_before_generation_or_writing():
    model = Generator()
    loaded = LoadedModel("local", {"model_name": "unused"}, Tokenizer(), model, torch.device("cpu"))
    with TemporaryDirectory() as directory:
        output = Path(directory) / "diagnostic"
        with pytest.raises(ValueError, match="does not reproduce the saved prompt IDs"):
            diagnose_boundaries(loaded, [{"prompt_token_ids": [1, 8, 8, 2], "prompt": "اب"}],
                                {}, {}, output, seed=42)
        assert not output.exists()
        assert not model.calls


def test_minimum_zero_override_and_greedy_decoding_apply_to_both_conditions():
    options = generation_options(dict(max_new_tokens=64, min_new_tokens=8, do_sample=True,
                                     temperature=0.7, top_p=0.9), greedy=True,
                                 max_new_tokens=None, min_new_tokens=0, pad_id=0)
    assert options["min_new_tokens"] == 0
    assert options["max_new_tokens"] == 64
    assert options["do_sample"] is False
    assert "temperature" not in options and "top_p" not in options


def test_four_conditions_isolate_token_types_and_eos_and_count_hidden_unk():
    class TypeSensitiveGenerator(Generator):
        def generate(self, input_ids, attention_mask, token_type_ids=None, **options):
            super().generate(input_ids, attention_mask, token_type_ids=token_type_ids, **options)
            continuation = [0, 6, 0, 6, 2] if token_type_ids is not None else [5, 2]
            return torch.cat((input_ids, torch.tensor([continuation])), dim=1)

    model = TypeSensitiveGenerator()
    loaded = LoadedModel("local", {"model_name": "unused"}, Tokenizer(), model, torch.device("cpu"))
    examples = [dict(sample_id=85, prompt="اب", prompt_token_ids=[1, 8, 9, 2], generated_text="old")]
    with TemporaryDirectory() as directory:
        output = Path(directory) / "diagnostic"
        report = diagnose_boundaries(loaded, examples, {"mixed_precision": "none"}, {}, output,
                                     seed=42, compare_token_types=True, progress=lambda _: None)
        records = [json.loads(line) for line in (output / "generations.jsonl").read_text().splitlines()]
        assert len(model.calls) == len(records) == len(report["summaries"]) == 4
        for a, b in [(0, 1), (2, 3)]:
            assert model.calls[a][:2] == model.calls[b][:2]  # Exact same IDs and attention mask.
            assert model.calls[a][2] == [[0] * len(model.calls[a][0][0])]
            assert model.calls[b][2] is None  # Omitted, rather than replaced with zeros.
            assert "token_type_ids" in records[a]["input_fields"]
            assert "token_type_ids" not in records[b]["input_fields"]
            assert records[a]["unknown_tokens"] == 2
            assert records[a]["unknown_token_fraction"] == 2 / 5
            assert report["summaries"][a]["unknown_token_fraction"] == 2 / 5
            assert report["summaries"][a]["blank_outputs"] == 1
            assert report["summaries"][b]["blank_outputs"] == 0
        assert model.calls[2][0][0] == model.calls[0][0][0][:-1]
        assert all(call[3:] == model.calls[0][3:] for call in model.calls)  # Settings and seed unchanged.
        assert examples[0]["prompt_token_ids"] == [1, 8, 9, 2]
        metadata = json.loads((output / "metadata.json").read_text())
        assert metadata["compare_token_types"] is True
        assert len(metadata["conditions"]) == 4


def test_token_type_comparison_rejects_tokenizers_without_that_field():
    class NoTypesTokenizer(Tokenizer):
        def __call__(self, texts, **kwargs):
            fields = super().__call__(texts, **kwargs)
            del fields["token_type_ids"]
            return fields

    model = Generator()
    loaded = LoadedModel("local", {"model_name": "unused"}, NoTypesTokenizer(), model, torch.device("cpu"))
    with TemporaryDirectory() as directory:
        output = Path(directory) / "diagnostic"
        with pytest.raises(ValueError, match="does not emit token_type_ids"):
            diagnose_boundaries(loaded, [{"prompt_token_ids": [1, 8, 9, 2], "prompt": "اب"}],
                                {}, {}, output, seed=42, compare_token_types=True)
        assert not output.exists()
        assert not model.calls


def test_normal_diagnostic_follows_configured_omit_policy():
    model = Generator()
    loaded = LoadedModel("local", {"model_name": "unused", "use_token_type_ids": False},
                         Tokenizer(), model, torch.device("cpu"))
    with TemporaryDirectory() as directory:
        output = Path(directory) / "diagnostic"
        report = diagnose_boundaries(
            loaded, [dict(sample_id=85, prompt="اب", prompt_token_ids=[1, 8, 9, 2], generated_text="old")],
            {"mixed_precision": "none"}, {}, output, seed=42, progress=lambda _: None,
        )
        assert len(model.calls) == 2
        assert all(call[2] is None for call in model.calls)
        assert all(row["token_type_condition"] == "configured_omit-v1" for row in report["summaries"])
        metadata = json.loads((output / "metadata.json").read_text())
        assert metadata["configured_token_type_ids_policy"] == "omit-v1"
