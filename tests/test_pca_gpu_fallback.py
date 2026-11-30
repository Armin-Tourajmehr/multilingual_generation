from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from src.pca_gpu import GPUPCACovarianceAccumulator


class PcaEighFallbackTests(unittest.TestCase):
    def test_cpu_float64_retry_is_used_when_primary_eigh_fails(self):
        # Construct a tiny accumulator directly so this numerical fallback can
        # be tested in CPU-only CI without requiring a CUDA device.
        acc = GPUPCACovarianceAccumulator.__new__(GPUPCACovarianceAccumulator)
        acc.hidden_dim = 2
        acc.device = torch.device("cpu")
        acc.count = 4
        acc.sum_x = torch.tensor([2.0, 6.0], dtype=torch.float32)
        acc.sum_xx = torch.tensor([[4.0, 2.0], [2.0, 20.0]], dtype=torch.float32)

        original_eigh = torch.linalg.eigh
        calls = {"n": 0}

        def fail_once_then_eigh(matrix):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("simulated CUDA failure")
            self.assertEqual(matrix.device.type, "cpu")
            self.assertEqual(matrix.dtype, torch.float64)
            return original_eigh(matrix)

        with patch("torch.linalg.eigh", side_effect=fail_once_then_eigh):
            pca = acc.finalize(2)

        self.assertEqual(pca.n_components, 2)
        self.assertEqual(tuple(pca.components.shape), (2, 2))
        self.assertTrue(torch.isfinite(pca.explained_variance).all())


if __name__ == "__main__":
    unittest.main()
