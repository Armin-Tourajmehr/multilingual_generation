"""Offline representation alignment checks; no pretrained downloads or GPU needed."""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import (
    BloomConfig, BloomForCausalLM, GPT2Config, GPT2LMHeadModel,
    LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM,
)

from src.modeling import (
    LoadedModel,
    forward_generated_texts_with_context,
    forward_text_batch,
    forward_texts_with_offsets,
    generate_batch,
    load_model,
    replay_prompt_and_continuation,
)


class CharacterTokenizer:
    """Small left-padding tokenizer with exact, transparent character offsets."""

    pad_token_id = 0
    all_special_ids = [0, 31]
    padding_side = "left"

    def __call__(self, texts, **kwargs):
        limit = kwargs.get("max_length") if kwargs.get("truncation") else None
        sequences = [[ord(char) - ord("a") + 1 for char in text[:limit]] for text in texts]
        if kwargs.get("return_tensors") is None:
            return {
                "input_ids": sequences,
                "offset_mapping": [[(j, j + 1) for j in range(len(ids))] for ids in sequences],
            }
        width = max((len(ids) for ids in sequences), default=0)
        ids = torch.zeros((len(texts), width), dtype=torch.long)
        mask = torch.zeros_like(ids)
        offsets = torch.zeros((len(texts), width, 2), dtype=torch.long)
        for i, sequence in enumerate(sequences):
            if sequence:
                start = width - len(sequence)
                ids[i, start:] = torch.tensor(sequence)
                mask[i, start:] = 1
                offsets[i, start:] = torch.tensor([(j, j + 1) for j in range(len(sequence))])
        result = {"input_ids": ids, "attention_mask": mask}
        if kwargs.get("return_offsets_mapping"):
            result["offset_mapping"] = offsets
        if kwargs.get("return_special_tokens_mask"):
            result["special_tokens_mask"] = (mask == 0).long()
        return result


class TypedCharacterTokenizer(CharacterTokenizer):
    """Emit a nonzero type field to exercise explicit omission/zeroing."""

    def __call__(self, texts, **kwargs):
        result = super().__call__(texts, **kwargs)
        if kwargs.get("return_tensors") is not None:
            result["token_type_ids"] = torch.full_like(result["input_ids"], 7)
        return result


class ModelingTests(unittest.TestCase):
    runtime = {"mixed_precision": "none"}

    @classmethod
    def setUpClass(cls):
        torch.manual_seed(42)
        cls.gpt = GPT2LMHeadModel(GPT2Config(
            n_layer=1, n_head=2, n_embd=16, vocab_size=32, n_positions=64,
            resid_pdrop=0, embd_pdrop=0, attn_pdrop=0,
        )).eval()
        cls.bloom = BloomForCausalLM(BloomConfig(
            n_layer=1, n_head=2, hidden_size=16, vocab_size=32,
            hidden_dropout=0, attention_dropout=0,
        )).eval()
        cls.llama = LlamaForCausalLM(LlamaConfig(
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
            hidden_size=16, intermediate_size=32, vocab_size=32, max_position_embeddings=64,
        )).eval()
        cls.qwen = Qwen3ForCausalLM(Qwen3Config(
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=8,
            hidden_size=16, intermediate_size=32, vocab_size=32, max_position_embeddings=64,
        )).eval()
        cls.models = (cls.gpt, cls.bloom, cls.llama, cls.qwen)

    def loaded(self, model=None):
        return LoadedModel("offline", {}, CharacterTokenizer(), model if model is not None else self.gpt, torch.device("cpu"))

    def test_raw_forward_is_padding_invariant(self):
        for model in self.models:
            with self.subTest(model=model.config.model_type):
                loaded = self.loaded(model)
                alone, alone_mask = forward_text_batch(loaded, ["ab"], None, self.runtime)
                batched, batch_mask = forward_text_batch(loaded, ["ab", "cdefg"], None, self.runtime)
                for single_layer, batch_layer in zip(alone, batched):
                    torch.testing.assert_close(
                        single_layer[0, alone_mask[0]], batch_layer[0, batch_mask[0]], atol=2e-6, rtol=2e-6,
                    )

    def test_offset_forward_is_padding_invariant(self):
        loaded = self.loaded()
        alone, _, _, alone_mask = forward_texts_with_offsets(loaded, ["ab"], None, self.runtime)
        batched, _, offsets, batch_mask = forward_texts_with_offsets(loaded, ["ab", "cdefg"], None, self.runtime)
        self.assertEqual(offsets[0][-2:], [(0, 1), (1, 2)])
        for single_layer, batch_layer in zip(alone, batched):
            torch.testing.assert_close(
                single_layer[0, torch.tensor(alone_mask[0]).bool()],
                batch_layer[0, torch.tensor(batch_mask[0]).bool()], atol=2e-6, rtol=2e-6,
            )

    def test_token_type_policy_matches_direct_gpt2_in_all_representation_paths(self):
        states = {}
        for enabled in (False, True):
            with self.subTest(use_token_type_ids=enabled):
                loaded = self.loaded()
                loaded.spec["use_token_type_ids"] = enabled
                loaded.tokenizer = TypedCharacterTokenizer()
                inputs = dict(input_ids=torch.tensor([[1, 2, 3]]), attention_mask=torch.ones(1, 3, dtype=torch.long),
                              position_ids=torch.arange(3)[None, :])
                if enabled:
                    inputs["token_type_ids"] = torch.zeros(1, 3, dtype=torch.long)
                with torch.inference_mode():
                    expected = self.gpt.base_model(**inputs, output_hidden_states=True, use_cache=False).hidden_states
                raw, _ = forward_text_batch(loaded, ["abc"], None, self.runtime)
                offsets, _, _, _ = forward_texts_with_offsets(loaded, ["abc"], None, self.runtime)
                replay, _ = replay_prompt_and_continuation(loaded, [[1, 2]], [[3]], self.runtime)
                for actual in (raw, offsets, replay):
                    for layer, reference in zip(actual, expected):
                        torch.testing.assert_close(layer, reference, atol=2e-6, rtol=2e-6)
                states[enabled] = raw[-1]
        self.assertFalse(torch.allclose(states[False], states[True]))

    def test_generation_and_replay_match_with_each_token_type_policy(self):
        for enabled in (False, True):
            with self.subTest(use_token_type_ids=enabled):
                loaded = self.loaded()
                loaded.spec["use_token_type_ids"] = enabled
                loaded.tokenizer = TypedCharacterTokenizer()
                observed = []
                fields = []

                def capture_inputs(module, args, kwargs):
                    fields.append(kwargs.get("token_type_ids"))

                def capture_output(module, args, output):
                    observed.append(output.last_hidden_state.detach().clone()[:, -1])

                hooks = [self.gpt.base_model.register_forward_pre_hook(capture_inputs, with_kwargs=True),
                         self.gpt.base_model.register_forward_hook(capture_output)]
                try:
                    with patch.object(loaded.tokenizer, "batch_decode", create=True, return_value=["", ""]):
                        ids, _, _, prompts = generate_batch(
                            loaded, ["ab", "cde"],
                            dict(max_new_tokens=3, min_new_tokens=0, do_sample=False), self.runtime,
                        )
                finally:
                    for hook in hooks:
                        hook.remove()
                self.assertEqual(len(observed), 3)
                if enabled:
                    self.assertTrue(all(value is not None and torch.count_nonzero(value) == 0 for value in fields))
                else:
                    self.assertTrue(all(value is None for value in fields))
                replay, padding = replay_prompt_and_continuation(loaded, prompts, ids, self.runtime)
                for step, actual in enumerate(observed):
                    positions = [pad + len(prompt) + step - 1 for pad, prompt in zip(padding, prompts)]
                    torch.testing.assert_close(replay[-1][torch.arange(2), positions], actual, atol=2e-6, rtol=2e-6)

    def test_replay_gathers_only_output_positions_and_zeros_padding(self):
        prompts = [[1, 2], [3], [4, 5, 6]]
        outputs = [[7, 8, 9], [], [10]]
        for model in self.models:
            with self.subTest(model=model.config.model_type):
                loaded = self.loaded(model)
                actual, ids, offsets, attention = forward_generated_texts_with_context(
                    loaded, prompts, outputs, ["ghi", "", "j"], self.runtime,
                )
                self.assertEqual(ids, outputs)
                self.assertEqual(offsets, [[(0, 1), (1, 2), (2, 3)], [], [(0, 1)]])
                self.assertEqual(attention, [[1, 1, 1], [], [1]])
                for sample, (prompt, output) in enumerate(zip(prompts, outputs)):
                    full_ids = torch.tensor([prompt + output])
                    kwargs = {"input_ids": full_ids, "attention_mask": torch.ones_like(full_ids)}
                    if model.config.model_type == "gpt2":
                        kwargs["position_ids"] = torch.arange(full_ids.shape[1])[None, :]
                    with torch.inference_mode():
                        expected = model.base_model(**kwargs, output_hidden_states=True, use_cache=False).hidden_states
                    for actual_layer, expected_layer in zip(actual, expected):
                        torch.testing.assert_close(
                            actual_layer[sample, :len(output)], expected_layer[0, len(prompt):], atol=2e-6, rtol=2e-6,
                        )
                        self.assertTrue(torch.equal(
                            actual_layer[sample, len(output):], torch.zeros_like(actual_layer[sample, len(output):]),
                        ))

    def test_replay_all_empty_continuations_has_zero_output_width(self):
        hidden, ids, offsets, attention = forward_generated_texts_with_context(
            self.loaded(), [[1], [2, 3]], [[], []], ["", ""], self.runtime,
        )
        self.assertEqual(ids, [[], []])
        self.assertEqual(offsets, [[], []])
        self.assertEqual(attention, [[], []])
        self.assertTrue(all(layer.shape == (2, 0, 16) for layer in hidden))

    def test_full_replay_predecessors_match_generation_step_states(self):
        prompts = [[1, 2], [3, 4, 5]]
        inputs = CharacterTokenizer()(["ab", "cde"], return_tensors="pt")
        for model in (self.gpt, self.bloom):
            with self.subTest(model=model.config.model_type):
                with torch.inference_mode():
                    generated = model.generate(
                        input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                        max_new_tokens=3, do_sample=False, eos_token_id=None, pad_token_id=0,
                        output_hidden_states=True, return_dict_in_generate=True,
                    )
                continuation_ids = generated.sequences[:, inputs["input_ids"].shape[1]:].tolist()
                full_layers, left_padding = replay_prompt_and_continuation(
                    self.loaded(model), prompts, continuation_ids, self.runtime,
                )
                self.assertEqual(left_padding, [1, 0])
                self.assertEqual(len(generated.hidden_states), 3)
                self.assertEqual(len(full_layers), len(generated.hidden_states[0]))
                for step, generation_layers in enumerate(generated.hidden_states):
                    predecessors = [pad + len(prompt) + step - 1 for pad, prompt in zip(left_padding, prompts)]
                    for replayed, observed in zip(full_layers, generation_layers):
                        self.assertEqual(replayed.shape, (2, 6, 16))
                        torch.testing.assert_close(
                            replayed[torch.arange(2), predecessors], observed[:, -1], atol=2e-6, rtol=2e-6,
                        )

    def test_replay_rejects_mismatched_batch_lengths(self):
        with self.assertRaisesRegex(ValueError, "Prompt IDs and generated IDs must have equal batch lengths"):
            replay_prompt_and_continuation(self.loaded(), [[1]], [], self.runtime)
        with self.assertRaisesRegex(ValueError, "Prompt IDs, generated IDs and generated texts must have equal batch lengths"):
            forward_generated_texts_with_context(self.loaded(), [[1]], [[2]], [], self.runtime)

    def test_replay_consumes_original_byte_tokens_and_control_ids_after_round_trip_mismatch(self):
        backend = Tokenizer(models.BPE(
            vocab={"[PAD]": 0, "Ã": 1, "©": 2, "Ã©": 3, "x": 4, "[CTRL]": 30, "[EOS]": 31},
            merges=[("Ã", "©")],
        ))
        backend.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        backend.decoder = decoders.ByteLevel()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="[PAD]", eos_token="[EOS]",
            additional_special_tokens=["[CTRL]"],
        )
        loaded = LoadedModel("offline", {}, tokenizer, self.gpt, torch.device("cpu"))
        prompt = [4, 4]
        generated = [1, 30, 2, 4, 31]
        text = tokenizer.decode(generated, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        self.assertEqual(text, "éx")
        self.assertEqual(tokenizer(text, add_special_tokens=False)["input_ids"], [3, 4])

        actual, ids, offsets, attention = forward_generated_texts_with_context(
            loaded, [prompt], [generated], [text], self.runtime,
        )
        self.assertEqual(ids, [generated])
        self.assertEqual(attention, [[1] * len(generated)])
        self.assertEqual(offsets[0][1], (0, 0))  # Internal control token.
        self.assertEqual(offsets[0][3], (1, 2))  # Suffix still aligns after the split byte token.
        self.assertEqual(offsets[0][4], (0, 0))  # EOS.
        full_ids = torch.tensor([prompt + generated])
        with torch.inference_mode():
            expected = self.gpt.base_model(
                input_ids=full_ids, attention_mask=torch.ones_like(full_ids),
                position_ids=torch.arange(full_ids.shape[1])[None, :],
                output_hidden_states=True, use_cache=False,
            ).hidden_states
        for actual_layer, expected_layer in zip(actual, expected):
            torch.testing.assert_close(actual_layer, expected_layer[:, len(prompt):])

    def test_generation_trims_padding_after_any_configured_eos(self):
        prompts = ["a", "b", "c"]
        raw_outputs = [[0, 29, 0, 0], [31, 4, 30, 0], [3, 4, 5, 0]]
        tokenizer = CharacterTokenizer()
        tokenizer.eos_token_id = 31
        model = SimpleNamespace(generate=lambda **kwargs: torch.tensor([
            [i + 1, *ids] for i, ids in enumerate(raw_outputs)
        ]))
        loaded = LoadedModel("offline", {}, tokenizer, model, torch.device("cpu"))
        generation = {"max_new_tokens": 4, "min_new_tokens": 0, "do_sample": False}
        with patch.object(tokenizer, "batch_decode", create=True, return_value=["x", "y", "z"]) as decode:
            for eos, expected in (([29, 30], [[0, 29], [31, 4, 30], raw_outputs[2]]), (None, raw_outputs)):
                with self.subTest(eos=eos):
                    model.generation_config = SimpleNamespace(eos_token_id=eos)
                    ids, _, _, _ = generate_batch(loaded, prompts, generation, self.runtime)
                    self.assertEqual(ids, expected)
                    self.assertEqual(decode.call_args.args[0], expected)

    def test_bloom_does_not_receive_unsupported_position_ids(self):
        recorded = []
        def capture(module, args, kwargs):
            recorded.append(set(kwargs))
        hook = self.bloom.base_model.register_forward_pre_hook(capture, with_kwargs=True)
        try:
            loaded = self.loaded(self.bloom)
            forward_text_batch(loaded, ["ab", "cdefg"], None, self.runtime)
            forward_generated_texts_with_context(loaded, [[1]], [[2]], ["b"], self.runtime)
        finally:
            hook.remove()
        self.assertEqual(len(recorded), 2)
        self.assertTrue(all("position_ids" not in names for names in recorded))

    def test_wrapped_model_position_fallback_is_cached(self):
        class WrappedModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = SimpleNamespace(model_type="custom")
                self.rejected_positions = 0

            def forward(self, input_ids, attention_mask, **kwargs):
                if "position_ids" in kwargs:
                    self.rejected_positions += 1
                    raise TypeError("forward() got an unexpected keyword argument 'position_ids'")
                return SimpleNamespace(hidden_states=(input_ids.float().unsqueeze(-1),))

        model = WrappedModel()
        loaded = self.loaded(model)
        forward_text_batch(loaded, ["ab"], None, self.runtime)
        forward_text_batch(loaded, ["ab"], None, self.runtime)
        self.assertEqual(model.rejected_positions, 1)

    def test_attention_implementation_is_only_passed_when_requested(self):
        for implementation in (None, "sdpa"):
            with self.subTest(implementation=implementation):
                spec = {"model_name": "offline", "torch_dtype": "float16"}
                if implementation is not None:
                    spec["attn_implementation"] = implementation
                tokenizer = SimpleNamespace(pad_token="<pad>", padding_side="right")
                with patch("src.modeling._resolve_device", return_value=torch.device("cuda")), \
                     patch("src.modeling.AutoTokenizer.from_pretrained", return_value=tokenizer), \
                     patch("src.modeling.AutoModelForCausalLM.from_pretrained", side_effect=RuntimeError("stop before loading")) as load:
                    with self.assertRaisesRegex(RuntimeError, "stop before loading"):
                        load_model("offline", spec, self.runtime)
                if implementation is None:
                    self.assertNotIn("attn_implementation", load.call_args.kwargs)
                else:
                    self.assertEqual(load.call_args.kwargs["attn_implementation"], "sdpa")


if __name__ == "__main__":
    unittest.main()
