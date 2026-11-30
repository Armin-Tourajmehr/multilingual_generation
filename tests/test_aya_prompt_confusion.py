"""Exercise Aya text filtering with a local chat template and saved score rows."""
import csv
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import WhitespaceSplit
from tokenizers.processors import TemplateProcessing
from transformers import PreTrainedTokenizerFast

from src.aya_prompt_tokens import AyaPromptTokenFilter
from src.language_confusion import save_language_confusion_report, summarize_language_confusion
from src.token_alignment import render_chat_prompt, tokenizer_special_ids


class AyaPromptConfusionTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.model_dir = Path(temporary.name) / "demo"
        self.model = "demo"
        self.languages = ["en", "fa"]
        self.template_kwargs = {"enable_thinking": False}

        vocabulary = ["[UNK]", "[BOS]", "[USR]", "[AST]", "Aya", "English", "فارسی", "Answer", "Think"]
        backend = Tokenizer(WordLevel(dict(zip(vocabulary, range(len(vocabulary)))), unk_token="[UNK]"))
        backend.pre_tokenizer = WhitespaceSplit()
        backend.post_processor = TemplateProcessing(single="[BOS] $A", special_tokens=[("[BOS]", 1)])
        self.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, unk_token="[UNK]", bos_token="[BOS]",
            additional_special_tokens=["[USR]", "[AST]"],
            chat_template=(
                "[USR] Aya {{ messages[0]['content'] | trim }} [AST]"
                "{% if add_generation_prompt %} Answer{% if enable_thinking %} Think{% endif %}{% endif %}"
            ),
        )

    def write_partition(self, directory, language, rows):
        path = self.model_dir / directory / f"{language}.parquet"
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=3)

    def save_prompt(self, language, prompt, max_input_tokens, *, saved_ids=None):
        text = render_chat_prompt(self.tokenizer, prompt, self.template_kwargs)
        ids = self.tokenizer(text, truncation=True, max_length=max_input_tokens)["input_ids"]
        self.write_partition("generated_outputs", language, [{
            "model": self.model, "input_language": language, "sample_id": "42",
            "prompt": prompt, "prompt_token_ids": ids if saved_ids is None else saved_ids,
        }])
        return ids

    def create_filter(self, max_input_tokens):
        return AyaPromptTokenFilter(
            self.model_dir, model=self.model, languages=self.languages, tokenizer=self.tokenizer,
            template_kwargs=self.template_kwargs, max_input_tokens=max_input_tokens,
        )

    def score_batch(self, ids):
        special_ids = tokenizer_special_ids(self.tokenizer)
        positions = [position for position, token_id in enumerate(ids) if token_id not in special_ids]
        return pa.record_batch({
            "sample_id": ["42"] * len(positions), "sequence_position": positions,
            "token_id": [ids[position] for position in positions],
        })

    def test_truncation_keeps_only_surviving_aya_positions(self):
        max_input_tokens = 5
        ids = self.save_prompt("fa", " فارسی Aya English ", max_input_tokens)
        self.assertEqual(self.tokenizer.convert_ids_to_tokens(ids), ["[BOS]", "[USR]", "Aya", "فارسی", "Aya"])
        keep = self.create_filter(max_input_tokens)(1, self.score_batch(ids))
        np.testing.assert_array_equal(keep, [False, True, True])

    def test_rejects_prompt_ids_from_different_tokenization(self):
        max_input_tokens = 12
        ids = self.save_prompt("en", "Aya English", max_input_tokens)
        ids[3] = self.tokenizer.convert_tokens_to_ids("فارسی")
        self.save_prompt("en", "Aya English", max_input_tokens, saved_ids=ids)
        with self.assertRaisesRegex(ValueError, "tokenized prompt does not match saved IDs"):
            self.create_filter(max_input_tokens)(0, self.score_batch(ids))

    def test_rejects_score_token_id_that_disagrees_with_saved_prompt(self):
        max_input_tokens = 12
        ids = self.save_prompt("en", "English", max_input_tokens)
        ids[3] = self.tokenizer.convert_tokens_to_ids("فارسی")
        with self.assertRaisesRegex(ValueError, "Prompt score token IDs differ"):
            self.create_filter(max_input_tokens)(0, self.score_batch(ids))

    def test_counts_aya_text_once_per_layer_and_writes_report(self):
        max_input_tokens = 12
        for language, prompt in (("en", " Aya English "), ("fa", "فارسی")):
            ids = self.save_prompt(language, prompt, max_input_tokens)
            rows = []
            for layer in (0, 1, 2):
                for row in self.score_batch(ids).to_pylist():
                    predicts_en = row["sequence_position"] == 2 or row["sequence_position"] == len(ids) - 1
                    if row["sequence_position"] == 3 and layer == 2:
                        predicts_en = True
                    rows.append({
                        **row, "model": self.model, "input_language": language, "layer": layer,
                        "P_en": float(predicts_en), "P_fa": float(not predicts_en),
                    })
            self.write_partition("prompt_token_posteriors", language, rows)

        prompt_filter = self.create_filter(max_input_tokens)
        summary = summarize_language_confusion(
            self.model_dir, model=self.model, candidates=self.languages, phase="prompt",
            aya_prompt_filter=prompt_filter,
        )
        np.testing.assert_array_equal(summary.layers, [1, 2])
        np.testing.assert_array_equal(summary.counts, [[[0, 2], [0, 1]], [[1, 1], [1, 0]]])
        self.assertEqual((prompt_filter.kept_rows, prompt_filter.total_rows), (6, 14))
        self.assertTrue(summary.aya_text_only)

        pdf_path = self.model_dir / "figures" / "aya_prompt_confusion.pdf"
        csv_path = pdf_path.with_suffix(".csv")
        save_language_confusion_report(pdf_path, csv_path, model=self.model, summaries=[summary])
        self.assertTrue(pdf_path.read_bytes().startswith(b"%PDF"))
        with csv_path.open(newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
        pooled = [row for row in rows if row["scope"] == "pooled"]
        self.assertEqual([int(row["count"]) for row in pooled], [1, 3, 1, 1])
