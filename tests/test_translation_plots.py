from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.translation_plots import load_direction_data, plot_translation_results


class TranslationPlotTests(unittest.TestCase):
    def _write_direction(self, root: Path, model: str, direction: str, source: str, target: str) -> None:
        folder = root / model / direction
        folder.mkdir(parents=True)
        rows = []
        for sample_id, (p_en, p_fa, p_ar) in enumerate(
            [(0.8, 0.1, 0.1), (0.2, 0.7, 0.1), (0.1, 0.8, 0.1)], start=1
        ):
            for layer in (1, 2):
                # Shift toward target at the later layer for this synthetic fixture.
                vals = (p_en, p_fa, p_ar)
                if layer == 2 and target == "fa":
                    vals = (0.1, 0.8, 0.1)
                elif layer == 2 and target == "en":
                    vals = (0.8, 0.1, 0.1)
                rows.append({
                    "model": model,
                    "direction": direction,
                    "source_language": source,
                    "target_language": target,
                    "sample_id": sample_id,
                    "layer": layer,
                    "num_output_tokens": 5,
                    "P_en": vals[0],
                    "P_fa": vals[1],
                    "P_ar": vals[2],
                })
        pd.DataFrame(rows).to_csv(folder / "sample_layer_summary.csv", index=False)
        pd.DataFrame({
            "model": [model] * 3,
            "direction": [direction] * 3,
            "source_language": [source] * 3,
            "target_language": [target] * 3,
            "sample_id": [1, 2, 3],
            "generated_text": ["generated one", "generated two", "generated three"],
            "generated_token_count": [5, 6, 4],
        }).to_csv(folder / "generated_outputs.csv", index=False)
        (folder / "run_metadata.json").write_text(
            '{"source_partition_rows_available": 3, "num_analyzed_tokens": 15}',
            encoding="utf-8",
        )

    def test_plotter_writes_all_direction_and_aggregate_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "results"
            output = Path(tmp) / "plots"
            self._write_direction(root, "mgpt", "en_to_fa", "en", "fa")
            self._write_direction(root, "mgpt", "fa_to_en", "fa", "en")

            report = plot_translation_results(
                root,
                output,
                models=["mgpt"],
                directions=["en_to_fa", "fa_to_en"],
                languages=["en", "fa", "ar"],
                language_names={"en": "English", "fa": "Persian", "ar": "Arabic"},
            )

            self.assertEqual(report["num_direction_runs"], 2)
            self.assertGreaterEqual(report["num_plot_files"], 16)
            self.assertTrue((output / "mgpt/en_to_fa/figures/all_language_posterior_heatmap.pdf").exists())
            self.assertTrue((output / "mgpt/fa_to_en/figures/source_target_posterior_by_layer.png").exists())
            self.assertTrue((output / "mgpt/figures/direction_target_posterior_comparison.pdf").exists())
            self.assertTrue((output / "generation_statistics.csv").exists())
            self.assertTrue((output / "final_layer_summary.csv").exists())
            self.assertTrue((output / "translation_analysis_report.md").exists())

    def test_loader_rejects_missing_posterior_language(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._write_direction(root, "mgpt", "en_to_fa", "en", "fa")
            with self.assertRaises(ValueError):
                load_direction_data(root, model="mgpt", direction="en_to_fa", languages=["en", "fa", "xx"])


if __name__ == "__main__":
    unittest.main()
