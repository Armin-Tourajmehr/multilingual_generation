#!/usr/bin/env python3
"""Run EN<->FA translation analysis for exactly one model, then plot it."""
from __future__ import annotations

import argparse
import json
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
from src.translation_directions import configured_directions, run_translation_directions


def _output_root(cfg: dict) -> Path:
    repo_root = Path(cfg["_repo_root"])
    root = Path(cfg["outputs"]["root_dir"])
    if not root.is_absolute():
        root = repo_root / root
    return root


def _cuda_preflight(cfg: dict) -> None:
    runtime = cfg["runtime"]
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required. Enable GPU in Kaggle Notebook settings.")
    requested = runtime.get("device", "cuda")
    if isinstance(requested, int) or (isinstance(requested, str) and requested.isdigit()):
        device_index = int(requested)
    elif str(requested).lower() in {"cuda", "gpu", "auto"}:
        device_index = 0
    elif str(requested).lower().startswith("cuda:"):
        try:
            device_index = int(str(requested).split(":", 1)[1])
        except ValueError as exc:
            raise RuntimeError(f"Invalid CUDA device setting: {requested}") from exc
    else:
        raise RuntimeError(f"This experiment is CUDA-only; runtime.device is {requested!r}.")
    if device_index < 0 or device_index >= torch.cuda.device_count():
        raise RuntimeError(
            f"cuda:{device_index} is unavailable; found {torch.cuda.device_count()} GPU(s)."
        )
    device = torch.device(f"cuda:{device_index}")
    print(f"PyTorch: {torch.__version__} | CUDA: {torch.version.cuda}")
    print(f"Visible CUDA devices: {torch.cuda.device_count()}")
    for index in range(torch.cuda.device_count()):
        visible_device = torch.device(f"cuda:{index}")
        visible_props = torch.cuda.get_device_properties(visible_device)
        print(
            f"GPU {index}: {torch.cuda.get_device_name(visible_device)} | "
            f"{visible_props.total_memory / (1024**3):.1f} GiB"
        )
    print(f"Input/preflight GPU: {torch.cuda.get_device_name(device)}")
    spec = next(spec for spec in cfg["models"].values() if spec.get("enabled", False))
    wants_bf16 = (
        str(cfg["runtime"].get("mixed_precision", "fp16")).lower() == "bf16"
        or spec.get("torch_dtype") == "bfloat16"
    )
    if wants_bf16 and not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16 is configured but unsupported by the selected GPU/PyTorch build.")
    print("CUDA preflight: PASS")


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Run exactly one selected model for English->Persian and Persian->English, "
            "then create its reports before you start another model."
        )
    )
    parser.add_argument("--model", required=True,
                        help="One config key: mgpt, bloom, qwen, or llama3_1_8b.")
    parser.add_argument("--config", default=str(ROOT / "configs" / "config.yaml"))
    parser.add_argument(
        "--samples-per-direction",
        type=int,
        default=1000,
        help=(
            "Maximum source samples per direction (default: 1000). "
            "The EN->FA and FA->EN run is therefore capped at 2000 generated outputs total."
        ),
    )
    parser.add_argument("--force-refit-pca", action="store_true")
    parser.add_argument("--force-refit-gmm", action="store_true")
    parser.add_argument("--skip-pos-annotation", action="store_true")
    parser.add_argument("--skip-plots", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.model not in cfg["models"]:
        parser.error(
            f"Unknown model '{args.model}'. Available keys: {', '.join(cfg['models'])}"
        )
    if args.samples_per_direction <= 0:
        parser.error("--samples-per-direction must be positive.")
    if args.samples_per_direction > 1000:
        parser.error(
            "This runner is configured for at most 2000 total outputs; "
            "--samples-per-direction cannot exceed 1000."
        )

    # Force a single-model run in memory. No manual YAML edits are needed, and
    # another enabled model can never start after this model completes.
    for key, spec in cfg["models"].items():
        spec["enabled"] = (key == args.model)

    if args.samples_per_direction is not None:
        cfg.setdefault("translation_directions", {})["samples_per_direction"] = args.samples_per_direction

    _cuda_preflight(cfg)
    seed = int(cfg["project"].get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_grad_enabled(False)

    translation_cfg = cfg.get("translation_directions", {})
    results_root = _output_root(cfg) / str(translation_cfg.get("output_dir", "translation_directions"))
    model_root = results_root / args.model
    model_root.mkdir(parents=True, exist_ok=True)
    status_path = model_root / "run_status.json"

    def write_status(status: str, message: str = "") -> None:
        status_path.write_text(
            json.dumps({"model": args.model, "status": status, "message": message},
                       ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    write_status("running_generation")
    print("\n" + "=" * 78)
    print(f"RUNNING ONE MODEL ONLY: {args.model} ({cfg['models'][args.model]['model_name']})")
    print("The other configured models will not be started in this run.")
    print("=" * 78, flush=True)

    try:
        run_translation_directions(
            cfg,
            force_refit_pca=args.force_refit_pca,
            force_refit_gmm=args.force_refit_gmm,
            selected_models=[args.model],
        )
    except Exception as exc:
        write_status("generation_failed", f"{type(exc).__name__}: {exc}")
        raise

    write_status("generation_completed")

    lexical = cfg.get("lexical_analysis", {})
    if (not args.skip_pos_annotation and lexical.get("enabled", True)
            and lexical.get("deferred", False)):
        try:
            from src.translation_postprocess import annotate_translation_outputs
            print("\nAnnotating this model's generated EN↔FA tokens with target-language POS on CPU...", flush=True)
            annotate_translation_outputs(
                cfg, models=[args.model],
                progress=lambda message: print(message, flush=True),
            )
        except Exception as exc:
            # POS is an optional report; do not lose the non-POS figures if
            # a Stanza resource cannot be installed/downloaded on this session.
            print(
                f"[WARN] POS annotation failed; continuing with other plots: "
                f"{type(exc).__name__}: {exc}",
                flush=True,
            )

    if not args.skip_plots and translation_cfg.get("enabled", True):
        from src.translation_reports import run_translation_reports
        from src.translation_plots import plot_translation_results

        print(f"\nCreating the original report suite for {args.model}...", flush=True)
        report = run_translation_reports(
            cfg, models=[args.model], output_root=results_root,
        )
        print(
            f"Original reports written: {report['num_reports_written']}; "
            f"skipped: {report['num_reports_skipped']}",
            flush=True,
        )

        directions = [item["name"] for item in configured_directions(cfg)]
        detailed_root = results_root / "translation_plots"
        print(f"Creating layer-wise translation plots for {args.model}...", flush=True)
        detailed = plot_translation_results(
            results_root,
            detailed_root,
            models=[args.model],
            directions=directions,
            languages=list(cfg["languages"]),
            language_names=cfg.get("language_names", {}),
        )
        print(f"Detailed plot files written: {detailed['num_plot_files']}", flush=True)
        print(f"Detailed plots: {detailed_root / args.model}", flush=True)

    write_status("completed")
    print("\n" + "=" * 78)
    print(f"DONE: {args.model}")
    print(f"Model outputs: {model_root}")
    print(f"Original reports: {model_root / 'figures'}")
    print(f"Next time, run another model with --model <model_key>.")
    print("=" * 78, flush=True)


if __name__ == "__main__":
    main()
