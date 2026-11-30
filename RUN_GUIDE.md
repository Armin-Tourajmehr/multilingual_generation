# Run guide

## 1. Install dependencies

Use a Python environment with a CUDA-compatible PyTorch build. In Kaggle, select **GPU** before running the notebook. Then install the remaining dependencies:

```bash
pip install -r requirements.txt
```

## 2. Prepare Aya CSVs

Run from the repository root (the scripts also support being called from elsewhere):

```bash
python scripts/prepare_aya.py --config configs/config.yaml
```

The script writes one CSV per configured language under `data/aya_language_datasets/`. It now includes Chinese (`zh`) and Japanese (`ja`). For future languages, standard ISO 639-3 codes are mapped to ISO 639-1 automatically when `pycountry` knows the mapping; explicit aliases remain for Aya dialect codes. If a configured language has no rows in the selected Aya dataset, preparation stops and names the missing language instead of creating an empty CSV.

For Estonian (`et`), Icelandic (`is`) and Norwegian (`"no"`), the same command supplements missing primary Aya rows from the `estonian`, `icelandic` and `norwegian` training subsets of `CohereLabs/aya_collection_language_split`. It writes `et.csv`, `is.csv` and `no.csv` for the configured languages. Quote `"no"` in both `languages` and `language_names` because YAML otherwise reads it as a boolean. Norwegian uses the collection's general `norwegian` subset, whose source code is `nor`.

Each supplement uses a seeded streaming shuffle with a 10,000-row buffer and selects up to `data.max_samples_per_language` nonempty prompts. Its source dataset, subset, split and original row IDs are saved in the language CSV, and the preparation summary reports the source for every language. Report the mixed source datasets when comparing languages, since Aya Collection contains translated/templated data. Preparation rewrites the configured language CSVs.

## 3. Run the full experiment

```bash
python scripts/run_experiment.py --config configs/config.yaml
```

mGPT and BLOOM are enabled by default and run sequentially in YAML order. Qwen3-8B and Llama 3.1 8B Instruct are configured but disabled; enable them explicitly for the intended comparison. They require substantially more GPU memory and may fail to load on a 16 GiB GPU. Llama access may require accepting Meta's license and authenticating with Hugging Face on the target server. For the full experiment, a model error stops the run.

Large-model settings have conservative per-model batch-size overrides. They do not guarantee that an 8B model will fit on every GPU; hardware capacity still matters. The PCA method retains GPU covariance statistics for all layers, so large hidden sizes add a noticeable GPU-memory requirement.

## 4. Run the smoke test

```bash
python scripts/run_experiment.py --config configs/config.yaml --smoke-test
```

This attempts all four models sequentially. It uses up to two Aya rows per language (40 rows per model across the current 20 languages), two Wikipedia documents per language, 16 PCA components, short input contexts and four generated tokens. It writes into `outputs/smoke_test/` and does not overwrite the full-run PCA/GMM cache under `outputs/pca_data/` and `outputs/aya_gmms/`. If an individual model fails (including out-of-memory or gated model access), smoke mode logs the error to `outputs/smoke_test/manifests/smoke_model_errors.json` and continues to the next model. Successful models' outputs remain available.

The smoke test avoids automatic Stanza downloads so it does not unexpectedly download 20 language packages. If the Stanza resources are not already installed, token rows clearly report `POS_UNAVAILABLE`; the rest of the end-to-end run can still be checked. For the full run, `lexical_analysis.download_missing_models: true` downloads missing tokenizer/POS resources on first use. On an offline server, download the Stanza resources in advance or set that option to false.

## 5. Important outputs

Under `outputs/analysis_results/<model>/`:

- `generated_outputs/<language>.parquet` stores the text and the original `prompt_token_ids` and `generated_token_ids` used for replay.
- `prompt_token_posteriors/<language>.parquet` scores the state after each non-special prompt token and uses positions in the saved prompt IDs.
- `token_posteriors/<language>.parquet` scores the state after each non-special generated token. `sequence_position` indexes the original generated IDs. POS alignment uses character offsets, with `no_offset` or `unaligned` when a token has no usable word span.
- `preceding_token_posteriors/<language>.parquet` scores the state just before each generated target with a predecessor. It uses the same generated-token keys as `token_posteriors` and also records the location and ID of the preceding token. Set `outputs.save_preceding_token_posteriors: false` to skip this view.
- `sentence_level_posteriors/<language>.parquet` averages the retained output-token scores per sample and layer, including tokens without POS alignment.
- `lexical_analysis/pos_posterior_summary/<language>.csv`: mean posterior for each candidate language grouped by layer and POS tag.
- `manifold/spectral_embedding_coordinates.csv`, per-layer PNGs and `spectral_embedding_all_layers.pdf`: Spectral Embedding of the per-language GMM centroids in PCA space.
- `analysis_counts.csv`: processed Aya row counts.

Compare the prompt and consumed-output files for the encoding versus generation analysis. Use the preceding-state file to study language affinity before the model emits a token. The manifold plots one GMM centroid per language per layer.

## 6. Rerunning after config changes

PCA and GMM caches carry configuration fingerprints. Changes to languages, reference data, model identity or revision, attention backend, sampling settings, or PCA configuration invalidate the corresponding caches. GMM keys also include input truncation, selected Aya texts and IDs, and the fitted PCA means and components for every layer. A change to those fitted coordinates automatically refits the GMMs. GMM caches created before basis fingerprints were added refit once. Use `--force-refit-pca` or `--force-refit-gmm` to force a refit.

## 7. B200 runs and deferred POS

Use `configs/b200_config.yaml` with a Blackwell-compatible PyTorch/CUDA build. It preserves model selections and experimental token/sample limits, uses BF16, removes batch-1 overrides for the optional 8B models, and writes to `outputs/b200/`.

```bash
python scripts/run_experiment.py --config configs/b200_config.yaml
python scripts/annotate_outputs.py --config configs/b200_config.yaml
```

The second command needs CPU/Stanza but no model/GPU, and can run later on a CPU worker sharing the output directory. It fills deferred POS fields in the token Parquet files and writes POS summaries. Keep `lexical_analysis.deferred: false` when inline tagging is desired. See the [README B200 section](README.md#b200) for batch tuning, performance logs and regression tests.

## 8. Bidirectional English/Persian generation

The additional translation-direction module uses the same shared PCA and all-language Aya GMM fit described above. It does not restrict the GMM to English/Persian: the PCA and GMM still cover all configured languages. Only the generation input partitions are English and Persian. Every English prompt is paired with an explicit instruction to answer in Persian; every Persian prompt is paired with an explicit instruction to answer in English. The instruction is placed before the source prompt so it remains visible if the model input is truncated on the right.

By default, generation uses **every usable row in the prepared `en.csv` and `fa.csv` partitions**. For example, 2,000 English rows and 1,500 Persian rows produce 2,000 English-to-Persian responses plus 1,500 Persian-to-English responses: 3,500 generated responses per model. The two directions are not sampled down to 200 rows.

`translation_directions.samples_per_direction` is `null` by default, which means all source rows. Set it to a positive integer only when you deliberately want a reproducible generation-only subset. The CLI flag `--samples-per-direction N` has the same optional-cap behavior.

This generation input policy is deliberately separate from the reference-space fit: Wikipedia PCA is unchanged, and Aya GMM still uses the original configured all-language sampling policy (`data.max_samples_per_language`, currently 2,000 per language). Thus reading every English/Persian row for generation does not increase or alter the GMM fitting data.

Run **one model per command**. This is the recommended workflow: when one model finishes, its reports and layer-wise plots are created immediately. A later model failure cannot interrupt or erase the finished model's plots or summaries. The selected model is enabled in memory, so you do not need to edit `configs/config.yaml` between runs.

```bash
python scripts/run_translation_model.py --config configs/config.yaml --model mgpt
python scripts/run_translation_model.py --config configs/config.yaml --model bloom
python scripts/run_translation_model.py --config configs/config.yaml --model qwen
python scripts/run_translation_model.py --config configs/config.yaml --model llama3_1_8b
```

Use the config that matches your GPU/runtime, for example `configs/b200_config.yaml` when running on B200. Qwen3-8B and Llama 3.1 8B need more GPU memory; Llama access may also require accepting Meta's license and authenticating with Hugging Face.

Each command runs only the named model, performs both EN→FA and FA→EN directions, then creates the original report suite and the detailed layer-wise translation plots. Direction-level CSV summaries are written to `outputs/translation_directions/<model>/<direction>/`; Parquet partitions are under `<model>/standard_analysis/`. PCA/GMM and generated outputs remain model-specific. Running another model does not overwrite the previous model's folders. `run_summary.csv`, `generation_counts.csv`, and `translation_report_index.csv` preserve entries from models completed in earlier runs.

To regenerate plots for an already completed model without loading the model or rerunning generation, use:

```bash
python scripts/plot_translation_directions.py --config configs/config.yaml --models mgpt
```

After running several models, create/update the combined summaries and cross-model figures with one plotting command:

```bash
python scripts/plot_translation_directions.py --config configs/config.yaml --models mgpt bloom qwen llama3_1_8b
```

The detailed plots are saved under `outputs/translation_directions/translation_plots/<model>/`; the original report suite is saved under `outputs/translation_directions/<model>/figures/`. The same commands accept `configs/b200_config.yaml` when using that preset. Deferred POS annotation is attempted after each selected model is released from GPU; if a Stanza resource is unavailable, the POS report is skipped while the other plots are still produced.
