from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import ConfigError, load_config, validate_config
from src.translation_directions import _load_source_rows, build_augmented_prompt, configured_directions


class TranslationDirectionTests(unittest.TestCase):
    def test_default_directions_are_english_to_persian_and_reverse(self):
        cfg = load_config(ROOT / "configs/config.yaml")
        directions = configured_directions(cfg)
        self.assertIsNone(cfg["translation_directions"]["samples_per_direction"])
        self.assertEqual(len(cfg["languages"]), 20)
        self.assertEqual(
            [(d["source_language"], d["target_language"]) for d in directions],
            [("en", "fa"), ("fa", "en")],
        )

    def test_module_rejects_non_en_fa_generation_directions(self):
        cfg = deepcopy(load_config(ROOT / "configs/config.yaml"))
        cfg["translation_directions"]["directions"].append({
            "name": "ar_to_en", "source_language": "ar", "target_language": "en",
            "instruction": "Answer in English.",
        })
        with self.assertRaises(ValueError):
            configured_directions(cfg)

    def test_instruction_is_added_before_source_prompt(self):
        prompt = build_augmented_prompt("  Explain neural networks.  ", "Answer in Persian.")
        self.assertEqual(prompt, "Answer in Persian.\n\nExplain neural networks.")

    def test_empty_prompts_or_instructions_are_rejected(self):
        with self.assertRaises(ValueError):
            build_augmented_prompt("  ", "Answer in Persian.")
        with self.assertRaises(ValueError):
            build_augmented_prompt("Explain this.", " ")

    def test_translation_config_rejects_non_configured_language(self):
        cfg = deepcopy(load_config(ROOT / "configs/config.yaml"))
        cfg["translation_directions"]["directions"][0]["target_language"] = "xx"
        with self.assertRaises(ConfigError):
            validate_config(cfg)


    def test_all_rows_are_loaded_for_generation_without_gmm_cap(self):
        import pandas as pd
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "aya"
            data_dir.mkdir()
            pd.DataFrame({
                "sample_id": range(1, 2001),
                "inputs": [f"English prompt {i}" for i in range(2000)],
                "targets": [f"English target {i}" for i in range(2000)],
            }).to_csv(data_dir / "en.csv", index=False)
            pd.DataFrame({
                "sample_id": range(1, 1501),
                "inputs": [f"Persian prompt {i}" for i in range(1500)],
                "targets": [f"Persian target {i}" for i in range(1500)],
            }).to_csv(data_dir / "fa.csv", index=False)

            cfg = {
                "_repo_root": root,
                "data": {
                    "root_dir": "aya",
                    "input_column": "inputs",
                    "sample_id_column": "sample_id",
                    "target_column": "targets",
                    # This cap is for GMM and must not cap generation rows.
                    "max_samples_per_language": 2000,
                },
            }
            english, english_available = _load_source_rows(cfg, "en", None, 42)
            persian, persian_available = _load_source_rows(cfg, "fa", None, 43)

            self.assertEqual(len(english), 2000)
            self.assertEqual(english_available, 2000)
            self.assertEqual(len(persian), 1500)
            self.assertEqual(persian_available, 1500)
            self.assertEqual(len(english) + len(persian), 3500)

    def test_optional_generation_cap_does_not_change_available_count(self):
        import pandas as pd
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data_dir = root / "aya"
            data_dir.mkdir()
            pd.DataFrame({
                "sample_id": range(1, 21),
                "inputs": [f"Prompt {i}" for i in range(20)],
            }).to_csv(data_dir / "en.csv", index=False)
            cfg = {
                "_repo_root": root,
                "data": {
                    "root_dir": "aya",
                    "input_column": "inputs",
                    "sample_id_column": "sample_id",
                },
            }
            selected, available = _load_source_rows(cfg, "en", 5, 42)
            self.assertEqual(len(selected), 5)
            self.assertEqual(available, 20)


if __name__ == "__main__":
    unittest.main()
