"""Regressions for language ratios whose stored probabilities have underflowed."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.gmm import GPULanguageGMM
from src.pos_likelihood import summarize_pos_likelihood
from src.token_likelihood import summarize_token_likelihood_ratios


class StableScoreTests(unittest.TestCase):
    def test_underflowed_probability_pairs_are_defined_with_saved_logs(self):
        gmm = GPULanguageGMM(
            torch.tensor([[0., 0.], [1000., 1000.], [1000., 1001.]]),
            torch.ones(3, 2), ["en", "fr", "sw"], torch.ones(3) / 3,
        )
        logs = gmm.log_posterior(torch.zeros(1, 2))[0].numpy()
        scores = gmm.posterior(torch.zeros(1, 2))[0].numpy()
        self.assertTrue(np.isfinite(logs).all())
        np.testing.assert_array_equal(scores, [1, 0, 0])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for phase in ("prompt_token_posteriors", "token_posteriors"):
                (root / phase).mkdir()
                for language in gmm.languages:
                    row = dict(model="demo", input_language=language, sample_id=1,
                               layer=1, upos="NOUN", pos_status="ok")
                    row.update({f"P_{name}": float(score) for name, score in zip(gmm.languages, scores)})
                    row.update({f"logP_{name}": float(score) for name, score in zip(gmm.languages, logs)})
                    pq.write_table(pa.Table.from_pylist([row]), root / phase / f"{language}.parquet")
            ratios = summarize_token_likelihood_ratios(
                root, model="demo", candidates=gmm.languages, phase="prompt",
            )
            counts = ratios.layers[1]
            self.assertEqual((counts.defined, counts.undefined, counts.infinite), (6, 0, 0))
            self.assertEqual((counts.below_one, counts.above_one), (3, 3))
            pos = summarize_pos_likelihood(root, model="demo", candidates=gmm.languages)
            self.assertEqual(int(pos.defined_pairs_by_pos.sum()), 6)
            self.assertEqual(int(pos.undefined_pairs_by_pos.sum()), 0)
            self.assertEqual(int(pos.dominated_pairs[-1].sum()), 3)

    def test_incomplete_log_score_pool_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "token_posteriors").mkdir()
            for language in ("en", "fr"):
                pq.write_table(pa.Table.from_pylist([dict(
                    model="demo", input_language=language, sample_id=1, layer=1,
                    P_en=1., P_fr=0., logP_en=0.,
                )]), root / "token_posteriors" / f"{language}.parquet")
            with self.assertRaisesRegex(ValueError, "log-probability candidate pool"):
                summarize_token_likelihood_ratios(root, model="demo", candidates=["en", "fr"], phase="generated")
