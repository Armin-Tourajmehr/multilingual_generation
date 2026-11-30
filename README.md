# Multilingual Representation Analysis — Kaggle Main Experiment

GPU-first implementation of the multilingual representation experiment across 20 configured languages with mGPT and BLOOM, plus optional Qwen and Llama runs.

## Experimental flow

```text
Wikipedia reference data
    ↓
model hidden states on GPU
    ↓
GPU covariance accumulation
    ↓
GPU eigendecomposition
    ↓
PCA (700 components)
    ↓
save/reuse PCA data
    ↓
complete Aya file for each language
    ↓
model hidden states on GPU
    ↓
PCA transform on GPU
    ↓
one diagonal, one-component GMM per language
    ↓
save/reuse Aya-fitted GMMs
    ↓
complete Aya analysis set
    ↓
generation (GPU, batch size 1)
    ↓
one causal replay of the original prompt and generated token IDs
    ↓
shared PCA projection and language posterior scoring per layer
    ↓
prompt, consumed-output and preceding-state scores + output sentence summaries
```

Wikipedia is used **only** to fit the shared PCA representation. In the main all-language experiment, the GMM is trained for every configured language on its configured Aya subset (up to `data.max_samples_per_language`, currently 2,000 valid rows), and that same selected subset is used for the main experiment's generation stage. The optional English/Persian translation-direction module has its own generation-input policy, documented below.

The configured one-component diagonal GMM is implemented with streaming sufficient statistics on CUDA. This is mathematically equivalent to a one-component diagonal Gaussian and avoids a CPU-side scikit-learn fitting step. `representation.equal_language_priors: true` uses uniform priors; otherwise priors reflect selected Aya row counts.

The optional bidirectional translation-direction experiment is implemented as an additional module, not a replacement pipeline. It reuses the same PCA cache and the same all-language Aya GMM cache. Only generation inputs are restricted to the English (`en`) and Persian (`fa`) Aya CSV partitions: every usable English row receives an explicit Persian-answer instruction, and every usable Persian row receives an explicit English-answer instruction. By default, generation uses all rows in both CSVs. The GMM still uses the configured Aya subset for **all 20 languages**.

## GPU and memory design

The repository is designed for a 14–16 GiB single-GPU environment such as a Kaggle T4.

The main model weights are loaded explicitly in FP16. mGPT/BLOOM run sequentially on `cuda:0`; no CPU offload or multi-GPU device map is used.

The memory-sensitive settings are deliberate:

```yaml
runtime:
  wikipedia_batch_size: 8
  evaluation_batch_size: 8
  generation_batch_size: 1
  max_input_tokens: 512
```

`evaluation_batch_size=8` is used for the representation/GMM pass. Generation uses a separate batch size of 1 because autoregressive generation has a much higher peak memory requirement.

`max_input_tokens=512` does **not** remove Aya samples. Every Aya row is still processed. It only truncates unusually long input prompts before the model forward/generation so a single T4 remains safe.

The CUDA allocator is configured with expandable segments to reduce fragmentation during the long run.

### What stays on GPU

All large tensor operations remain on CUDA:

- transformer forward passes
- hidden-state tensors
- PCA covariance accumulation
- PCA eigendecomposition
- PCA transforms
- GMM sufficient-statistics accumulation
- GMM posterior calculations

Large hidden-state tensors are never converted to NumPy or copied to CPU.

### What necessarily uses CPU

The operating system and Python runtime still handle ordinary I/O and text work:

- CSV/Parquet reading and writing
- tokenization and text decoding
- output metadata
- small token-ID/posterior records required for serialization

These are not used for the numerical PCA/GMM/model computation.

## Avoiding redundant computation

The PCA stage performs one streaming Wikipedia pass per model. It accumulates the exact global covariance statistics directly on GPU and then computes the PCA once.

The Aya stage has two passes by design:

1. **Pass 1:** process the complete Aya input set and fit the final per-language GMMs.
2. **Pass 2:** process the complete Aya input set again for generation and posterior analysis.

During analysis, each layer's PCA and GMM score each selected replay position once. The same scores feed the prompt and continuation views and the consumed-output sentence summaries.

## Models and languages

Enabled models:

- `ai-forever/mGPT`
- `bigscience/bloom-560m`

Configured languages:

```text
ar bn en es eu fa fr hi id ja ml mr ne pt sw ta te ur vi zh
```

Models run sequentially so GPU memory is released between models.

## Repository layout

```text
configs/config.yaml
scripts/
    prepare_aya.py
    run_experiment.py
    annotate_outputs.py
    run_translation_directions.py
    annotate_translation_outputs.py
    plot_translation_directions.py
    plot_language_affinity.py
    plot_prompt_nmi.py
    plot_language_confusion.py
    plot_token_likelihood_ratios.py
    plot_aya_prompt_confusion.py
    analyze_pos_likelihood_ratios.py
src/
    config.py
    data.py
    gmm.py
    modeling.py
    pca_gpu.py
    pipeline.py
    translation_directions.py
    translation_postprocess.py
    translation_reports.py
    translation_plots.py
tests/
    test_smoke.py
    test_translation_directions.py
    test_translation_plots.py
```

Aya CSV files are kept outside the repository's source tree history and are expected under:

```text
data/aya_language_datasets/
```

## Installation

### Local CUDA environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

A CUDA-capable PyTorch installation is required.

### B200

Use a Blackwell-compatible PyTorch/CUDA environment and its matching NVIDIA driver. The generic `torch>=2.3` requirement alone does not establish Blackwell support; use the GPU provider's supported image or an appropriate current PyTorch CUDA build. See [PyTorch's Blackwell/CUDA guidance](https://pytorch.org/blog/pytorch-2-12-release-blog/).

From the repository root:

```bash
python scripts/prepare_aya.py --config configs/b200_config.yaml
python scripts/run_experiment.py --config configs/b200_config.yaml
```

The B200 preset uses BF16 model weights/autocast, larger batches and separate `outputs/b200/` caches/results. PCA/GMM accumulation remains FP32. It preserves the default model selections, model IDs, sample caps and token limits; enable Qwen/Llama explicitly if required. The initial batches are 128/64/32 for mGPT/BLOOM (Wikipedia/Aya/generation) and 64/32/16 for the optional 8B models. These are starting points to benchmark on the actual GPU. The loader now accepts per-model `attn_implementation`; this preset uses SDPA for supported models and eager attention for BLOOM, which does not support SDPA at the project's minimum Transformers version.

POS tagging is deferred in this preset to keep the CPU tagger outside the GPU job. Once the GPU job finishes, run the following on a CPU machine that can access the same outputs and Stanza resources:

```bash
python scripts/annotate_outputs.py --config configs/b200_config.yaml
```

This annotates existing token Parquet files atomically and creates the usual POS summaries without loading a language model. Posterior columns and row order are preserved. The POS fields and summaries become available as each file finishes. Set `lexical_analysis.deferred: false` for inline tagging, or `lexical_analysis.enabled: false` to omit POS analysis. `save_pos_posterior_summary: false` suppresses summaries in either mode.

Use `--workers 6` on a six-CPU allocation to annotate independent model and language files concurrently. Each parallel worker limits OpenMP, MKL, and Arrow to one thread per pool. The command prints progress by model and language as work proceeds. The default is one worker. Each worker has its own Stanza pipeline and Parquet batch, so reduce the worker count or `--batch-size` if memory is tight.

`runtime.posterior_batch_size` controls GPU posterior chunks (B200 preset: 4,096). Output metadata is shared between layers, posterior results cross to CPU once per generation batch, and Parquet is built directly from columns. `gc_collect_every_batches: 0` disables repeated full Python garbage collection inside the generation loop; model cleanup still runs. Positive values collect at the configured batch interval.

With `runtime.log_performance: true`, each model writes `performance.json` under its analysis results, containing phase elapsed times and peak GPU allocation. Benchmark a short regular run with representative lengths and batches, then increase one phase's batch at a time until throughput stops improving or memory becomes limiting. Smoke mode forces batches to 1 and checks correctness/access rather than throughput. GPU speedups have not been established by the offline tests.

The corrected mask-relative positions make mGPT representations independent of left padding. PCA/GMM fingerprints include the position policy, attention setting, input truncation and selected Aya content, so old fits rebuild automatically. Avoid mixing these corrected results with earlier cached fits.

Offline regression tests use small randomly initialized models and do not download checkpoints:

```bash
python -m pip install pytest
python -m pytest -q
```

### Kaggle

Create a Kaggle notebook with **GPU** and **Internet** enabled. Then:

```python
!git clone https://github.com/<USERNAME>/<REPOSITORY>.git
%cd <REPOSITORY>
!pip install -q -r requirements.txt
```

Prepare the complete Aya language files:

```python
!python scripts/prepare_aya.py
```

Run the experiment:

```python
!python scripts/run_experiment.py --config configs/config.yaml
```

The program performs a CUDA preflight before loading any model and exits immediately when a GPU is unavailable.


## Bidirectional English/Persian translation-direction experiment

This experiment is added alongside the existing main analysis. It does not replace `scripts/run_experiment.py`, modify the Wikipedia PCA procedure, or refit a two-language-only GMM. The flow is:

```text
All 20 Wikipedia language partitions -> existing 700-d GPU covariance PCA
All 20 Aya language partitions      -> existing one-component diagonal GMM per language/layer

English Aya input  + English instruction to answer in Persian -> Persian output
Persian Aya input  + Persian instruction to answer in English -> English output

Generated output token hidden states -> existing PCA transforms -> posterior over all 20 GMM languages
```

The two target-language instructions are set in `translation_directions.directions` in both configuration presets. By default, every usable row in `en.csv` is used for English-to-Persian generation and every usable row in `fa.csv` is used for Persian-to-English generation. For example, 2,000 English rows plus 1,500 Persian rows result in 3,500 generated responses per enabled model. Set `translation_directions.samples_per_direction` to a positive integer, or pass `--samples-per-direction N`, only when you intentionally want a reproducible generation-only subset. This generation policy does **not** affect the all-language GMM training set. Aya reference targets, when present in the CSV, are copied into the generated-output report but are not used as generation input.

Run **one model per command** from the repository root after preparing the normal Aya files. The selected model runs alone, and its reports and layer-wise plots are created immediately after generation. You do not need to edit the model-enabled flags in the YAML between runs:

```bash
python scripts/run_translation_model.py --config configs/config.yaml --model mgpt
python scripts/run_translation_model.py --config configs/config.yaml --model bloom
python scripts/run_translation_model.py --config configs/config.yaml --model qwen
python scripts/run_translation_model.py --config configs/config.yaml --model llama3_1_8b
```

For B200, use `configs/b200_config.yaml` instead. Qwen3-8B and Llama 3.1 8B require sufficient GPU memory; Llama access may require accepting Meta's license and authenticating with Hugging Face.

Optional overrides:

```bash
# Use 50 source prompts in each direction for mGPT
python scripts/run_translation_model.py --config configs/config.yaml --model mgpt --samples-per-direction 50

# Force only this model's PCA/GMM reference caches to be recomputed
python scripts/run_translation_model.py --config configs/config.yaml --model mgpt --force-refit-pca --force-refit-gmm
```

Output layout (under the configured `outputs.root_dir`):

```text
translation_directions/
  <model>/
    en_to_fa/                         # direction-level CSV summaries and token posterior link
    fa_to_en/
    standard_analysis/
      prompt_token_posteriors/{en,fa}.parquet
      token_posteriors/{en,fa}.parquet
      sentence_level_posteriors/{en,fa}.parquet
      generated_outputs/{en,fa}.parquet
    figures/                          # original report suite, restricted to EN/FA inputs
    manifold/                          # shared all-language GMM-centroid reference plot
  run_summary.csv
  translation_report_index.csv
```

Only English and Persian are written as source/input partitions. Every saved prompt/generated token row still has `P_<language>` columns for all configured GMM candidate languages. `sample_layer_summary.csv` averages generated-token posteriors within each sample/layer; `layer_summary.csv` averages those sample-level values by layer. This lets the analysis track whether output representations shift from the source language toward the requested target while retaining the complete GMM candidate set.

The standard pipeline and its outputs remain unchanged. Both experiments can reuse the same `outputs/pca_data/` and `outputs/aya_gmms/` caches when model identity, reference data and fit settings match.

## Reusing PCA data

The default PCA root is:

```text
outputs/pca_data/
```

A completed model directory contains:

```text
outputs/pca_data/<model>/layer_000.pt
outputs/pca_data/<model>/layer_001.pt
...
outputs/pca_data/<model>/metadata.json
```

Provide another location when PCA has already been generated:

```bash
python scripts/run_experiment.py \
  --config configs/config.yaml \
  --pca-path /kaggle/working/my_pca_data
```

Use `--force-refit-pca` only when an intentional PCA rebuild is required.

## Aya GMM outputs

GMMs are stored separately:

```text
outputs/aya_gmms/<model>/layer_000.pt
outputs/aya_gmms/<model>/layer_001.pt
...
outputs/aya_gmms/<model>/aya_gmm_fit_counts.csv
outputs/aya_gmms/<model>/aya_gmm_sample_counts.csv
outputs/aya_gmms/<model>/metadata.json
```

`aya_gmm_sample_counts.csv` is a coverage audit. The run fails when the number of processed Aya sample rows does not exactly match the validated input count for any language.

## Analysis outputs

```text
outputs/analysis_results/<model>/
    generated_outputs/<language>.parquet
    prompt_token_posteriors/<language>.parquet
    token_posteriors/<language>.parquet
    preceding_token_posteriors/<language>.parquet
    sentence_level_posteriors/<language>.parquet
    analysis_counts.csv
```

`generated_outputs` records the prompt and continuation IDs used for replay, alongside the decoded text. The continuation includes the sampled stop token when present.

`prompt_token_posteriors` scores the state after consuming each non-special prompt token. `sequence_position` is the zero-based index into the saved `prompt_token_ids`. The saved IDs reflect truncation and any enabled chat template, including its ordinary text tokens. These prompt scores are in-sample under the current Aya GMM fit.

`token_posteriors` scores the contextual state after consuming each non-special generated token. `sequence_position` indexes the original continuation IDs. Character spans and POS tags are aligned separately. Tokens with ambiguous spans or whitespace still have scores and carry a `no_offset` or `unaligned` POS status.

`preceding_token_posteriors` scores the state immediately before each non-special generated token that has a predecessor. Its `sequence_position` and `token_id` identify the generated target. `context_segment`, `context_position`, and `context_token_id` identify the state-bearing token in the saved prompt or continuation IDs. The first generated token uses the final prompt state. Later tokens use the immediately previous continuation position, which can contain a special token.

Join `preceding_token_posteriors` to `token_posteriors` on `model`, `input_language`, `sample_id`, `sequence_position`, and `layer` to attach POS information for the generated target.

Set `outputs.save_preceding_token_posteriors: false` in your YAML config to skip the preceding-state view. The setting defaults to `true`. All current plots and deferred POS annotation work with the setting disabled. When reusing an output directory with the setting disabled, the run removes old preceding-state files for the model and languages it processes. Use a separate output directory to retain those results.

Use the prompt and consumed-output scores to compare the same kind of state across phases. The preceding-state scores describe the context available before the model emitted each target. All three views use the same per-layer PCA, fitted language GMMs, and priors. Prompt scoring adds one row per retained prompt token and layer, so it can substantially increase the size of the Parquet outputs.

Token-level probability columns use `float32`, the precision used by the GMM. `sentence_level_posteriors` averages the scores of all retained tokens per Aya sample and layer in `float64`, including tokens without a POS alignment. The report and annotation scripts also accept existing files with `float64` token scores.

### Figure 1 — Prompt and continuation language affinity

Run the report after the experiment finishes. It reads the saved Parquet files on CPU.

```bash
python scripts/plot_language_affinity.py --config configs/b200_config.yaml
```

The B200 preset writes `outputs/b200/analysis_results/<model>/figures/figure1_language_affinity.pdf`. Each page shows one source language with prompt, continuation, and paired difference heatmaps. The first two panels share a 0–100% posterior scale. The difference uses a zero-centered scale in percentage points, shared across all pages and models in the command.

The report averages prompt tokens within each Aya item and layer, then pairs those means with `sentence_level_posteriors` using the same item and layer. Each matched item contributes equally to both phases. Items without scored tokens in either phase are excluded from that layer, and the page reports the paired counts. The command lists and skips source languages without any paired items. The prompt scores are in-sample for the Aya fit. Continuations are grouped by prompt language.

Use `--models mgpt` and `--languages en fa` to select pages while keeping the configured candidate-language pool. For a copy of the run on another machine, use `--results-dir` to point at the directory containing the model folders and `--output-dir` to choose where to write the reports.

### Layerwise prompt language NMI

Generate an all-languages NMI plot on CPU from the saved `prompt_token_posteriors` and `token_posteriors`.

```bash
python scripts/plot_prompt_nmi.py --config configs/b200_config.yaml
```

The B200 preset writes `outputs/b200/analysis_results/figures/prompt_language_nmi.pdf` with separate prompt-token and generated-token panels and one curve per enabled model in each. For each phase and transformer layer, the script pools all scored tokens across the configured languages. It assigns each token to its highest-posterior language, breaking ties in the configured language order, then computes NMI with arithmetic entropy normalization against the saved `input_language` labels. Both panels exclude the embedding layer.

The generated-token panel measures the association between consumed generation states and the **prompt language**. Both phases use the fitted Aya GMMs, for which the prompt scores are in-sample.

Every selected model needs scored tokens for every configured language at each plotted layer in both panels. Use `--prompt-only` for a prompt-only report, `--models` to select models, and `--results-dir` to point to an archived analysis results directory. Use `--output-dir` to write the PDF elsewhere.

### GMM confusion, token ratios, and POS

Run the reports on CPU after the experiment completes.

```bash
python scripts/plot_language_confusion.py --config configs/b200_config.yaml
python scripts/plot_token_likelihood_ratios.py --config configs/b200_config.yaml
python scripts/analyze_pos_likelihood_ratios.py --config configs/b200_config.yaml
```

Reports go under `outputs/b200/analysis_results/<model>/figures/` with the B200 preset.

- `language_confusion.pdf` and `language_confusion.csv` use the highest-posterior component as the predicted language. Matrix rows are source prompt languages, and columns are predicted components. The PDF shows row-normalized matrices pooled across selected layers. The CSV includes counts and row rates per layer and pooled.
- `token_likelihood_ratios.pdf`, `token_likelihood_ratios.csv`, and `token_likelihood_histogram.csv` use the paper's ratio \(P(A\mid h)/P(B\mid h)\) for each scored token and every candidate \(B\ne A\). The report shows the layerwise shares below, at, and above 1 and the pooled histogram below 1. It counts \(0/0\) as undefined and excludes those pairs from the fractions. Positive numerators over zero denominators contribute to the above-1 category.
- `pos_likelihood_ratios.pdf` and `pos_likelihood_ratios.csv` report which UPOS tags make up the below-threshold pairs and what fraction of each tag's pairs fall below the threshold. The thresholds are 0.1, 0.2, 0.3, 0.4, 0.5, and 1.0. The report uses aligned UPOS tags from generated tokens. `pos_likelihood_coverage.csv` records usable and excluded rows by prompt language. If you deferred POS tagging, run `python scripts/annotate_outputs.py --config configs/b200_config.yaml` first.

The confusion and ratio reports include both prompt and generated tokens by default. Use `--phase prompt` or `--phase generated` to select one. Each report accepts `--models`, `--layers`, `--results-dir`, and `--output-dir`. For example, `--models mgpt --layers $(seq 3 14)` selects the mGPT layer range used for the paper's confusion matrix. All reports pool the configured test languages and use transformer layers starting at 1.

The reference language \(A\) is the saved `input_language` in both phases. The ratios use the saved posteriors, which include the fitted language priors. Prompt scores are in-sample under the Aya GMM fit. The saved POS tags are produced with Stanza configured for the prompt language. These reports count model-token observations, while the paper averaged subtoken hidden states to obtain word representations before scoring. [Shani and Basirat, Sections 4.3 and 5](https://aclanthology.org/2025.blackboxnlp-1.7.pdf)

### Prompt confusion on Aya text tokens

Run this CPU report to count only the Aya text positions in saved chat-formatted Llama and Qwen prompts.

```bash
python scripts/plot_aya_prompt_confusion.py --config configs/local_config.yaml
```

Use the original run config so the template arguments and input token limit match. You can pass the saved `run_config.json` to `--config` along with `--results-dir` pointing to its `analysis_results` directory. The report defaults to `llama3_1_8b` and `qwen`. Use `--models` to select one, and `--layers` to select specific transformer layers. If the tokenizer has changed since the run, point the model's `model_name` at its original tokenizer snapshot in a copy of the config.

The script reads `generated_outputs/<language>.parquet` for Aya text and saved prompt token IDs, and `prompt_token_posteriors/<language>.parquet` for the scores. It loads only the original fast tokenizer, checks that re-encoding reproduces the saved IDs, and keeps tokens whose character spans lie entirely inside the Aya text. The stored hidden states retain their original chat context. The existing `language_confusion` files stay available for comparison with the new `aya_prompt_confusion.pdf` and `aya_prompt_confusion.csv` under each model's `figures` directory. Use `--output-dir` to write them under a separate root.

## Other run metadata

```text
outputs/manifests/aya_input_summary.csv
outputs/run_config.json
```

The effective configuration, including the resolved PCA path, is written to `run_config.json`.

## Validation

Run the lightweight tests before a full experiment:

```bash
pytest -q
```

These tests validate the main configuration, the 18-language setup, GPU-only numerical interfaces, and the Kaggle-safe generation settings.


## Runtime optimizations

The main experiment is designed for a single NVIDIA T4-class GPU. PCA and Aya GMM statistics are computed on CUDA. Generation uses the model's cache, then a causal forward pass replays the original prompt and continuation IDs to collect contextual hidden states. Saved PCA and Aya-GMM fits are reused automatically on subsequent runs. Use `--force-refit-pca` or `--force-refit-gmm` for a deliberate refit.

The default Kaggle configuration uses FP16, generation batch size 1 for peak-memory safety, representation batch size 8, and a 512-token maximum input length. This processes every configured Aya sample row; only inputs longer than the configured token limit are truncated.

Example:

```bash
python scripts/run_experiment.py --config configs/config.yaml
```

To deliberately rebuild saved artifacts:

```bash
python scripts/run_experiment.py --config configs/config.yaml --force-refit-pca --force-refit-gmm
```


## Bidirectional English/Persian generation

Run `python scripts/run_translation_model.py --config configs/config.yaml --model mgpt` to execute one model in isolation. Replace `mgpt` with `bloom`, `qwen`, or `llama3_1_8b` when you are ready for another model. English prompts receive a Persian-answer instruction; Persian prompts receive an English-answer instruction. The default is all available source rows, not a 200-row sample. With 2,000 English and 1,500 Persian source rows, each model produces 3,500 responses. Each run creates that model's plots before exiting.

The generation source-row policy does not change the existing reference space: Wikipedia PCA remains unchanged, and Aya GMM remains fitted across all configured languages using the existing `data.max_samples_per_language` sampling cap. Set `translation_directions.samples_per_direction` to a positive integer, or pass `--samples-per-direction N`, only to request an explicit generation-only subset. Counts are written to `outputs/translation_directions/generation_counts.csv`.

## Translation-direction plots and reports

The translation run uses the **same report implementations as the original all-language experiment**, but only the two configured Aya input partitions are included:

- `en.csv`: English Aya prompt, explicit instruction to answer in Persian.
- `fa.csv`: Persian Aya prompt, explicit instruction to answer in English.

The PCA reference space and GMM candidate inventory remain unchanged and still contain every configured language. This does **not** create 20 source-language reports. It creates reports for only the two translation directions; all GMM language posterior columns remain available as comparison candidates, as in the original analysis.

The report suite reuses the repository's original plotting and aggregation functions:

| Original report | EN↔FA output |
|---|---|
| Figure 1 language affinity | One PDF with two pages: English-source and Persian-source prompts; each page compares prompt and generated continuation scores over the full GMM candidate set. |
| Prompt/generated language NMI | One PDF comparing prompt-token and generated-token NMI, pooled over only the English and Persian input partitions. |
| Language confusion | Prompt and generated confusion matrices; two input-language rows (`en`, `fa`) and all configured GMM candidate columns. |
| Token posterior likelihood ratios | Original prompt/generated token-ratio report, pooling only EN/FA inputs and comparing the source-language posterior against the other GMM candidates. |
| Aya prompt confusion | Aya-text-only prompt report for chat-template models, excluding the added target-language instruction from the Aya text span. |
| POS likelihood ratios | Original POS-conditioned report for generated tokens. POS tagging uses the requested output language for each direction; the ratio numerator remains the Aya input language. |
| GMM-centroid Spectral Embedding | Shared reference-space plot from the unchanged all-language GMM. This is the only figure that intentionally visualizes all GMM languages as reference centroids rather than EN/FA generation sources. |

The EN/FA-specific reports are saved under `outputs/translation_directions/<model>/figures/`. Their underlying token-level files are saved under `outputs/translation_directions/<model>/standard_analysis/` in the same partitioned layout used by the original reports. The shared GMM Spectral Embedding is saved under `outputs/translation_directions/<model>/manifold/`.

The single-model runner creates both the original report suite and the detailed layer-wise translation plots immediately after generation. To recreate plots for an already completed model without loading the model or rerunning generation (for example, to recover mGPT plots after another model failed), run:

```bash
python scripts/plot_translation_directions.py --config configs/config.yaml --models mgpt
```

After multiple models have completed, build the combined summary tables and cross-model comparisons by naming all completed models:

```bash
python scripts/plot_translation_directions.py --config configs/config.yaml --models mgpt bloom qwen llama3_1_8b
```

Detailed translation plots are under `outputs/translation_directions/translation_plots/<model>/`; the original reports are under `outputs/translation_directions/<model>/figures/`. The same commands work with `configs/b200_config.yaml`. Deferred POS annotation is attempted after the selected model is released from GPU; if a required Stanza resource is unavailable, the POS report is skipped while the other reports remain available.
