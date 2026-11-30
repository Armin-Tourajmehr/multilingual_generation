from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class ConfigError(ValueError):
    """Raised when experiment configuration is incomplete or inconsistent."""


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)

    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if not isinstance(cfg, dict):
        raise ConfigError("Configuration must be a YAML mapping.")

    validate_config(cfg)
    resolved_config = path.resolve()
    repo_root = resolved_config.parent.parent if resolved_config.parent.name == "configs" else resolved_config.parent
    cfg["_repo_root"] = str(repo_root)
    return cfg


def validate_config(cfg: dict[str, Any]) -> None:
    required = [
        "project", "languages", "language_names", "data", "wikipedia",
        "models", "generation", "representation", "runtime", "outputs",
    ]
    missing = [key for key in required if key not in cfg]
    if missing:
        raise ConfigError(f"Missing config sections: {missing}")

    langs = cfg["languages"]
    names = cfg["language_names"]
    if not isinstance(langs, list) or not langs or any(not isinstance(x, str) or not x for x in langs):
        raise ConfigError("languages must be a non-empty list of language codes.")
    if len(langs) != len(set(langs)):
        raise ConfigError("Duplicate languages in config.")
    if not isinstance(names, dict) or set(langs) != set(names):
        raise ConfigError("languages and language_names must contain the same codes.")
    if any(not isinstance(names[lang], str) or not names[lang].strip() for lang in langs):
        raise ConfigError("Every configured language needs a non-empty display name.")

    data = cfg["data"]
    for key in ("root_dir", "input_column", "sample_id_column"):
        if not data.get(key):
            raise ConfigError(f"data.{key} is required.")
    if data.get("input_column") != "inputs":
        raise ConfigError("Aya input_column must be 'inputs'.")
    _positive_int(data.get("max_samples_per_language"), "data.max_samples_per_language")
    if not isinstance(data.get("sampling_seed", cfg["project"].get("seed", 42)), int):
        raise ConfigError("data.sampling_seed must be an integer.")

    wiki = cfg["wikipedia"]
    if not wiki.get("dataset_name"):
        raise ConfigError("wikipedia.dataset_name is required.")
    _positive_int(wiki.get("max_samples_per_language"), "wikipedia.max_samples_per_language")
    _positive_int(wiki.get("max_tokens_per_document"), "wikipedia.max_tokens_per_document")

    models = cfg["models"]
    if not isinstance(models, dict) or not models:
        raise ConfigError("models must be a non-empty mapping.")
    enabled_models = []
    for name, spec in models.items():
        if not isinstance(spec, dict):
            raise ConfigError(f"models.{name} must be a mapping.")
        if not isinstance(spec.get("enabled", False), bool):
            raise ConfigError(f"models.{name}.enabled must be true or false.")
        if spec.get("enabled", False):
            enabled_models.append(name)
            if not spec.get("model_name"):
                raise ConfigError(f"models.{name}.model_name is required for enabled models.")
        dtype = spec.get("torch_dtype", "auto")
        if dtype not in {"auto", "float16", "bfloat16", "float32", None}:
            raise ConfigError(f"Unsupported torch_dtype for model {name}: {dtype}")
        overrides = spec.get("runtime_overrides", {})
        if not isinstance(overrides, dict):
            raise ConfigError(f"models.{name}.runtime_overrides must be a mapping.")
        for key in ("wikipedia_batch_size", "evaluation_batch_size", "generation_batch_size", "max_input_tokens", "posterior_batch_size"):
            if key in overrides:
                _positive_int(overrides[key], f"models.{name}.runtime_overrides.{key}")
        attention = spec.get("attn_implementation")
        if attention is not None and (not isinstance(attention, str) or not attention.strip()):
            raise ConfigError(f"models.{name}.attn_implementation must be a non-empty string.")
    if not enabled_models:
        raise ConfigError("At least one model must be enabled.")

    rep = cfg["representation"]
    _positive_int(rep.get("pca_dim"), "representation.pca_dim")
    if rep.get("pca_solver") != "gpu_covariance":
        raise ConfigError("Main experiment uses GPU covariance PCA.")
    if rep.get("gmm_components") != 1 or rep.get("gmm_covariance_type") != "diag":
        raise ConfigError("This implementation requires one diagonal Gaussian per language/layer.")
    if float(rep.get("gmm_reg_covar", 0.0)) <= 0:
        raise ConfigError("representation.gmm_reg_covar must be positive.")
    if not isinstance(rep.get("equal_language_priors", False), bool):
        raise ConfigError("representation.equal_language_priors must be true or false.")

    gen = cfg["generation"]
    _positive_int(gen.get("max_new_tokens"), "generation.max_new_tokens")
    if gen.get("do_sample", True):
        if float(gen.get("temperature", 0.7)) <= 0:
            raise ConfigError("generation.temperature must be positive.")
        if not 0 < float(gen.get("top_p", 0.9)) <= 1:
            raise ConfigError("generation.top_p must be in (0, 1].")

    runtime = cfg["runtime"]
    for key in ("evaluation_batch_size", "wikipedia_batch_size", "generation_batch_size", "max_input_tokens"):
        _positive_int(runtime.get(key), f"runtime.{key}")
    _positive_int(runtime.get("posterior_batch_size", 512), "runtime.posterior_batch_size")
    gc_interval = runtime.get("gc_collect_every_batches", 0)
    if isinstance(gc_interval, bool) or not isinstance(gc_interval, int) or gc_interval < 0:
        raise ConfigError("runtime.gc_collect_every_batches must be a non-negative integer.")
    if not isinstance(runtime.get("log_performance", False), bool):
        raise ConfigError("runtime.log_performance must be true or false.")
    if runtime.get("require_gpu", False) and runtime.get("device", "cuda") not in {"cuda", "gpu", "auto"}:
        raise ConfigError("GPU-only runtime.device must be cuda, gpu, or auto.")
    mixed_precision = str(runtime.get("mixed_precision", "fp16")).lower()
    if mixed_precision not in {"fp16", "bf16", "none", "off", "false"}:
        raise ConfigError("runtime.mixed_precision must be fp16, bf16, or disabled.")

    if not isinstance(cfg["outputs"].get("save_preceding_token_posteriors", True), bool):
        raise ConfigError("outputs.save_preceding_token_posteriors must be true or false.")

    translation = cfg.get("translation_directions")
    if translation is not None and not isinstance(translation, dict):
        raise ConfigError("translation_directions must be a mapping.")
    if translation is not None and not isinstance(translation.get("enabled", True), bool):
        raise ConfigError("translation_directions.enabled must be true or false.")
    if translation is not None and translation.get("enabled", True):
        sample_limit = translation.get("samples_per_direction")
        if sample_limit is not None:
            _positive_int(sample_limit, "translation_directions.samples_per_direction")
        if not isinstance(translation.get("sampling_seed", cfg["project"].get("seed", 42)), int):
            raise ConfigError("translation_directions.sampling_seed must be an integer.")
        directions = translation.get("directions")
        if not isinstance(directions, list) or not directions:
            raise ConfigError("translation_directions.directions must be a non-empty list.")
        direction_names = set()
        for index, direction in enumerate(directions):
            if not isinstance(direction, dict):
                raise ConfigError(f"translation_directions.directions[{index}] must be a mapping.")
            name = direction.get("name")
            source = direction.get("source_language")
            target = direction.get("target_language")
            instruction = direction.get("instruction")
            if not all(isinstance(value, str) and value.strip() for value in (name, source, target, instruction)):
                raise ConfigError(f"translation_directions.directions[{index}] needs non-empty name, source_language, target_language and instruction.")
            if name in direction_names:
                raise ConfigError(f"Duplicate translation direction name: {name}")
            direction_names.add(name)
            if source not in langs or target not in langs:
                raise ConfigError(f"Translation direction {name} uses a language outside languages.")
            if source == target:
                raise ConfigError(f"Translation direction {name} must use different source and target languages.")
        generation_overrides = translation.get("generation_overrides", {})
        if not isinstance(generation_overrides, dict):
            raise ConfigError("translation_directions.generation_overrides must be a mapping.")
        if "max_new_tokens" in generation_overrides:
            _positive_int(generation_overrides["max_new_tokens"], "translation_directions.generation_overrides.max_new_tokens")

    lexical = cfg.get("lexical_analysis", {})
    if not isinstance(lexical.get("enabled", True), bool):
        raise ConfigError("lexical_analysis.enabled must be true or false.")
    for key, default in (("deferred", False), ("save_pos_posterior_summary", True)):
        if not isinstance(lexical.get(key, default), bool):
            raise ConfigError(f"lexical_analysis.{key} must be true or false.")
    spectral = cfg.get("spectral_embedding", {})
    if spectral.get("enabled", True):
        _positive_int(spectral.get("n_components", 2), "spectral_embedding.n_components")
        _positive_int(spectral.get("n_neighbors", 5), "spectral_embedding.n_neighbors")
    smoke = cfg.get("smoke_test", {})
    if smoke:
        _positive_int(smoke.get("samples_per_language", 5), "smoke_test.samples_per_language")
        _positive_int(smoke.get("wikipedia_samples_per_language", 10), "smoke_test.wikipedia_samples_per_language")


def _positive_int(value: Any, key: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ConfigError(f"{key} must be a positive integer.")


def enabled_models(cfg: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Return enabled models in configuration insertion order."""
    return [(name, spec) for name, spec in cfg["models"].items() if spec.get("enabled", False)]
