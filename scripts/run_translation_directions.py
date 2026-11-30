#!/usr/bin/env python3
"""Run bidirectional English/Persian generation using the existing PCA/GMM fit."""
from __future__ import annotations

import argparse
import os
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch

from src.config import load_config
from src.modeling import _resolve_device
from src.translation_directions import run_translation_directions


def cuda_preflight(cfg: dict) -> None:
    device = _resolve_device(cfg["runtime"])
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"GPU memory: {torch.cuda.get_device_properties(device).total_memory / (1024**3):.1f} GiB")
    wants_bf16 = str(cfg["runtime"].get("mixed_precision", "fp16")).lower() == "bf16" or any(
        spec.get("enabled", False) and spec.get("torch_dtype") == "bfloat16"
        for spec in cfg["models"].values()
    )
    if wants_bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is configured but unsupported by the selected GPU/PyTorch build.")
    print("CUDA preflight: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run English->Persian and Persian->English generation and layer-wise language posteriors."
    )
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument("--pca-path", default=None, help="Override the shared PCA cache directory.")
    parser.add_argument("--force-refit-pca", action="store_true")
    parser.add_argument("--force-refit-gmm", action="store_true")
    parser.add_argument(
        "--models",
        default=None,
        help="Optional comma-separated enabled model keys, e.g. mgpt,bloom.",
    )
    parser.add_argument(
        "--samples-per-direction",
        type=int,
        default=None,
        help="Optional generation-only cap per direction. Omit it to process every usable row in the source CSV.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Do not create the original repository report suite after generation.",
    )
    parser.add_argument(
        "--skip-pos-annotation",
        action="store_true",
        help="Keep POS annotation deferred; the POS report may be skipped until scripts/annotate_translation_outputs.py is run.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.samples_per_direction is not None:
        if args.samples_per_direction <= 0:
            parser.error("--samples-per-direction must be positive.")
        cfg.setdefault("translation_directions", {})["samples_per_direction"] = args.samples_per_direction

    cuda_preflight(cfg)
    seed = int(cfg["project"].get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_grad_enabled(False)

    selected_models = [item.strip() for item in args.models.split(",") if item.strip()] if args.models else None
    run_translation_directions(
        cfg,
        pca_path=args.pca_path,
        force_refit_pca=args.force_refit_pca,
        force_refit_gmm=args.force_refit_gmm,
        selected_models=selected_models,
    )

    # B200 keeps POS deferred during generation. Once all models have been
    # released from the GPU, annotate the two translation outputs on CPU so the
    # original POS-conditioned report can also be generated.
    lexical = cfg.get("lexical_analysis", {})
    if (not args.skip_pos_annotation and lexical.get("enabled", True)
            and lexical.get("deferred", False)):
        from src.translation_postprocess import annotate_translation_outputs

        model_keys = selected_models or [
            name for name, spec in cfg["models"].items() if spec.get("enabled", False)
        ]
        print("\nAnnotating generated EN↔FA tokens with target-language POS on CPU...", flush=True)
        annotate_translation_outputs(
            cfg, models=model_keys,
            progress=lambda message: print(message, flush=True),
        )

    # Reuse the repository's original plotting/report modules on CPU after the
    # selected models have been released from GPU memory. Only the two EN/FA
    # source partitions are included; posterior candidate columns remain the
    # full configured GMM language inventory.
    if not args.skip_plots and cfg.get("translation_directions", {}).get("enabled", True):
        from src.translation_reports import run_translation_reports

        repo_root = Path(cfg["_repo_root"])
        output_root = Path(cfg["outputs"]["root_dir"])
        if not output_root.is_absolute():
            output_root = repo_root / output_root
        translation_cfg = cfg.get("translation_directions", {})
        results_root = output_root / str(translation_cfg.get("output_dir", "translation_directions"))
        model_keys = selected_models or [
            name for name, spec in cfg["models"].items() if spec.get("enabled", False)
        ]
        print("\nCreating the original repository report suite for EN↔FA directions on CPU...", flush=True)
        report = run_translation_reports(cfg, models=model_keys, output_root=results_root)
        print(f"Reports written: {report['num_reports_written']}; skipped: {report['num_reports_skipped']}.", flush=True)
        print(f"Report index: {report['report_index']}", flush=True)


if __name__ == "__main__":
    main()
