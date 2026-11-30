"""CPU POS annotation for the bidirectional translation experiment."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Callable

from .translation_directions import configured_directions


def annotate_translation_outputs(
    cfg: dict[str, Any],
    *,
    models: list[str] | None = None,
    batch_size: int = 65536,
    progress: Callable[[str], None] | None = None,
):
    """Annotate EN->FA and FA->EN generated-token Parquet partitions.

    ``annotate_token_file`` accepts a single Stanza language per partition. For
    translation runs that language is the requested target language, while the
    posterior-ratio analysis continues to use the source Aya language.
    """
    from .postprocess import annotate_token_file

    section = cfg.get("translation_directions", {})
    directions = configured_directions(cfg)
    enabled = [name for name, spec in cfg["models"].items() if spec.get("enabled", False)]
    selected = list(models) if models is not None else enabled
    unknown = set(selected).difference(cfg["models"])
    if unknown:
        raise ValueError(f"Unknown model keys for translation POS annotation: {sorted(unknown)}")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    repo_root = Path(cfg.get("_repo_root", Path.cwd()))
    output_root = Path(cfg["outputs"]["root_dir"])
    if not output_root.is_absolute():
        output_root = repo_root / output_root
    results_root = output_root / str(section.get("output_dir", "translation_directions"))

    lexical = dict(cfg.get("lexical_analysis", {}))
    if not lexical.get("enabled", True):
        if progress:
            progress("POS annotation is disabled by lexical_analysis.enabled=false; skipping.")
        return []
    stanza_root = Path(lexical.get("stanza_model_dir", "outputs/stanza_resources"))
    if not stanza_root.is_absolute():
        stanza_root = repo_root / stanza_root
    lexical["stanza_model_dir"] = str(stanza_root)

    results = []
    for model_key in selected:
        model_root = results_root / model_key / "standard_analysis"
        model_name = str(cfg["models"][model_key].get("model_name", model_key))
        for direction in directions:
            source = direction["source_language"]
            target = direction["target_language"]
            token_path = model_root / "token_posteriors" / f"{source}.parquet"
            generated_path = model_root / "generated_outputs" / f"{source}.parquet"
            if progress:
                progress(f"[{model_key}/{source}_to_{target}] POS tagging generated tokens as {target}.")
            result = annotate_token_file(
                token_path,
                generated_path,
                model=model_name,
                language=target,
                languages=list(cfg["languages"]),
                lexical_config=lexical,
                summary_path=None,
                batch_size=batch_size,
                progress=progress,
            )
            results.append((model_key, source, target, result))
    return results
