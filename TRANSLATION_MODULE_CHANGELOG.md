# Bidirectional English/Persian translation module: repository changes

This update is additive to the `b200-ku` repository.

## Preserved from the original repository

- Existing Wikipedia PCA and all-language Aya GMM implementation and configuration.
- Existing main experiment entry point, model definitions, data preparation, output schemas, and cache behavior.
- All original plotting/report scripts and their supporting `src/` modules.
- Original GMM-centroid Spectral Embedding implementation.

## Added for English/Persian generation

- `src/translation_directions.py`: complete-row English-to-Persian and Persian-to-English generation using the existing PCA/GMM reference space.
- Standard-layout analysis partitions for only `en` and `fa` source inputs: prompt-token posterior, generated-token posterior, sentence-level generated posterior, and generated outputs. Each posterior row retains `P_<language>` columns for the entire configured GMM language inventory.
- Prompt-token scores are saved as well as generated-token scores, allowing the original prompt/continuation reports to be reused.
- Generated-token POS annotations use the requested target language's Stanza pipeline. The ratio numerator in the original POS/token-likelihood analyses remains the source Aya prompt language.
- `src/translation_reports.py`: calls the original affinity, NMI, confusion, token-ratio, Aya prompt filtering, and POS report functions with source partitions restricted to `en` and `fa` while retaining all GMM candidate columns.
- `scripts/run_translation_directions.py`: GPU experiment runner; by default it runs the original report suite after model cleanup.
- `scripts/plot_translation_directions.py`: regenerates the same report suite on CPU without rerunning generation.
- The original `src.manifold.save_language_manifold` Spectral Embedding is generated from the same all-language GMM centroids as a shared reference-space diagnostic.
- `tests/test_translation_directions.py` and `tests/test_translation_plots.py`: regression tests for translation generation and the retained experimental plot helper.

## Reports produced for the translation experiment

The reports are not generated for 20 input languages. They are generated for the two configured directions only:

1. English Aya prompt -> Persian requested output.
2. Persian Aya prompt -> English requested output.

The same original chart families are reused:

- Figure 1 language affinity: two pages, one per source prompt language, with prompt and generated continuation scores across the full GMM candidate inventory.
- Prompt/generated language NMI: pooled over only the `en` and `fa` source partitions.
- Language confusion: two input-language rows (`en`, `fa`) against all GMM posterior candidate columns, for prompt and generated phases.
- Token posterior likelihood ratios: prompt and generated phases, source-language posterior divided by each other GMM candidate.
- Aya prompt confusion: Aya text-only prompt tokens for chat-template models, with the injected target instruction excluded from the Aya content span.
- POS-conditioned posterior ratios: generated tokens tagged with the direction's requested output-language tagger; the likelihood-ratio numerator remains the source prompt language, matching the original analysis definition.
- Spectral Embedding: the shared all-language GMM centroid reference visualization. It is not an extra generation direction.

The translation reports live under `outputs/translation_directions/<model>/figures/`. Standard-layout source partitions live under `outputs/translation_directions/<model>/standard_analysis/`, and the shared Spectral Embedding lives under `<model>/manifold/`.

The earlier `src/translation_plots.py` helper is retained for compatibility/regression coverage but is not the default plotting path for this translation task. The default path is `src/translation_reports.py`, which reuses the original repository report implementations.
