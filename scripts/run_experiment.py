#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# Reduce CUDA allocator fragmentation on long-running Kaggle jobs.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch

from src.config import load_config
from src.modeling import _resolve_device
from src.pipeline import run
from src.smoke import build_smoke_config


def cuda_preflight(cfg: dict) -> None:
    """Check usable kernels, not only driver visibility, before downloading models."""
    device = _resolve_device(cfg["runtime"])
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"Compiled CUDA architectures: {torch.cuda.get_arch_list()}")
    print(f"Visible GPU count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        props = torch.cuda.get_device_properties(i)
        print(f"GPU {i}: {props.name} | {props.total_memory / (1024**3):.1f} GiB")
    print(f"Selected device: {device} | capability: {torch.cuda.get_device_capability(device)}")
    wants_bf16 = str(cfg["runtime"].get("mixed_precision", "fp16")).lower() == "bf16" or any(
        spec.get("enabled", False) and spec.get("torch_dtype") == "bfloat16"
        for spec in cfg["models"].values()
    )
    with torch.cuda.device(device):
        bf16_supported = torch.cuda.is_bf16_supported()
        print(f"BF16 supported: {bf16_supported}")
        if wants_bf16 and not bf16_supported:
            raise RuntimeError("BF16 was requested but is unsupported by the selected GPU/PyTorch build.")
        dtype = torch.bfloat16 if wants_bf16 else torch.float32
        try:
            probe = torch.ones((32, 32), device=device, dtype=dtype)
            result = probe @ probe
            torch.cuda.synchronize(device)
            if not torch.isfinite(result).all().item():
                raise RuntimeError("CUDA preflight produced non-finite values.")
        except RuntimeError as exc:
            raise RuntimeError(
                "CUDA kernel preflight failed. Use a PyTorch/CUDA build and NVIDIA driver "
                "that support this GPU (including Blackwell support for B200)."
            ) from exc
    print("CUDA preflight: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the GPU-only multilingual representation experiment."
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument(
        "--pca-path",
        default=None,
        help="Path where PCA layer files are stored/reused. Defaults to runtime.pca_data_path.",
    )
    parser.add_argument(
        "--force-refit-pca",
        action="store_true",
        help="Recompute PCA even when a matching PCA cache exists.",
    )
    parser.add_argument(
        "--force-refit-gmm",
        action="store_true",
        help="Recompute Aya GMMs even when a matching saved fit exists.",
    )
    parser.add_argument(
        "--replay-saved-outputs", action="store_true",
        help="Rescore original saved prompt/continuation IDs, including stable log probabilities, without generating new text.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run all configured smoke models with 2 Aya samples x 20 languages (40 max/model) in outputs/smoke_test; model errors are logged and the next model is attempted.",
    )
    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.smoke_test:
        cfg = build_smoke_config(cfg)
        print("SMOKE TEST MODE: limited samples and isolated outputs are enabled.")
        print(f"Sample cap per language: {cfg['data']['max_samples_per_language']}")
        print(f"Wikipedia documents per language: {cfg['wikipedia']['max_samples_per_language']}")
        print(f"PCA dimensions: {cfg['representation']['pca_dim']}")
        print(f"Enabled smoke-test models: {[k for k, v in cfg['models'].items() if v.get('enabled')]}")
        print(f"Continue to next model after a model error: {cfg.get('smoke_test', {}).get('continue_on_model_error', False)}")

    cuda_preflight(cfg)

    seed = int(cfg["project"]["seed"])
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_grad_enabled(False)

    pca_path = args.pca_path
    if args.smoke_test:
        # Always isolate smoke PCA data, even if a custom full-run --pca-path was supplied.
        pca_path = cfg["runtime"]["pca_data_path"]

    run(
        cfg,
        pca_path=pca_path or cfg["runtime"].get("pca_data_path"),
        force_refit_pca=args.force_refit_pca,
        force_refit_gmm=args.force_refit_gmm,
        replay_saved_outputs=args.replay_saved_outputs,
    )


if __name__ == "__main__":
    main()
