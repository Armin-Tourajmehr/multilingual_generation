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

Wikipedia is used **only** to fit the shared PCA representation. For every configured language, the GMM is trained on the configured Aya subset (up to `data.max_samples_per_language`, currently 2,000 valid rows). The same selected prompts are used for generation; there is no independent Aya train/test split.

The configured one-component diagonal GMM is implemented with streaming sufficient statistics on CUDA. This is mathematically equivalent to a one-component diagonal Gaussian and avoids a CPU-side scikit-learn fitting step. `representation.equal_language_priors: true` uses uniform priors; otherwise priors reflect selected Aya row counts.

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
ar bn en es eu fa fr hi id ml mr ne pt sw ta te ur vi
```

Models run sequentially so GPU memory is released between models.

### Per-model token-type inputs

Set `use_token_type_ids` directly on each model, alongside `use_chat_template`:

```yaml
models:
  gptbase_dom_het3_1000mb:
    enabled: true
    model_name: /work/data/models/RISE/models/gptbase_dom_het3_1000mb/
    model_type: causal_lm
    use_chat_template: false
    use_token_type_ids: false
    torch_dtype: float16
```

`false` omits the `token_type_ids` input even if the tokenizer returns it. This is the default when the setting is absent. `true` supplies an all-zero token-type tensor for these single-sequence causal inputs, including during saved-ID replay. Use `true` only when this matches the model's training and its architecture accepts the field; zeros are active embedding inputs in GPT-2. This switch does not change BOS/EOS tokens, chat formatting, or token IDs. It belongs in the model entry, not `runtime_overrides`.

The same policy applies to Wikipedia/PCA forwards, Aya/GMM forwards, generation, prompt scoring, and continuation replay. The selected policy is printed at model load and recorded in PCA/GMM metadata and new `generated_outputs` Parquet files. Cache fingerprints include it: old caches without policy tracking are rebuilt once, and changing the setting automatically rebuilds affected PCA/GMM caches. An unchanged subsequent run reuses matching caches.

After correcting this setting for an affected checkpoint, run `scripts/run_experiment.py` normally to refit and regenerate continuations, then redo deferred POS annotation and the reports. `--replay-saved-outputs` only rescores existing text. It rejects new saved files with a different recorded token-type policy; older files without that metadata remain readable with a warning. Use a separate output root and PCA path if you want to retain previous results for comparison.

## Repository layout

```text
configs/config.yaml
scripts/
    prepare_aya.py
    run_experiment.py
src/
    config.py
    data.py
    gmm.py
    modeling.py
    pca_gpu.py
    pipeline.py
tests/
    test_smoke.py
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
- `token_likelihood_ratios.pdf`, `token_likelihood_ratios.csv`, and `token_likelihood_histogram.csv` use the paper's ratio \(P(A\mid h)/P(B\mid h)\) for each scored token and every candidate \(B\ne A\). The report shows the layerwise shares below, at, and above 1 and the pooled histogram below 1. Saved log scores allow stable comparisons even when both probability columns are zero. For legacy files without log scores, the report counts \(0/0\) as undefined and excludes those pairs from the fractions; positive numerators over zero denominators contribute to the above-1 category.
- `pos_likelihood_ratios.pdf` and `pos_likelihood_ratios.csv` report which UPOS tags make up the below-threshold pairs and what fraction of each tag's pairs fall below the threshold. The thresholds are 0.1, 0.2, 0.3, 0.4, 0.5, and 1.0. The report uses aligned UPOS tags from generated tokens. `pos_likelihood_coverage.csv` records usable and excluded rows by prompt language. If you deferred POS tagging, run `python scripts/annotate_outputs.py --config configs/b200_config.yaml` first.

The confusion and ratio reports include both prompt and generated tokens by default. Use `--phase prompt` or `--phase generated` to select one. Each report accepts `--models`, `--layers`, `--results-dir`, and `--output-dir`. For example, `--models mgpt --layers $(seq 3 14)` selects the mGPT layer range used for the paper's confusion matrix. All reports pool the configured test languages and use transformer layers starting at 1.

The reference language \(A\) is the saved `input_language` in both phases. The ratios use the saved posteriors, which include the fitted language priors. Prompt scores are in-sample under the Aya GMM fit. The saved POS tags are produced with Stanza configured for the prompt language. These reports count model-token observations, while the paper averaged subtoken hidden states to obtain word representations before scoring. [Shani and Basirat, Sections 4.3 and 5](https://aclanthology.org/2025.blackboxnlp-1.7.pdf)

### Repairing POS coverage and underflowed ratios

Token-level Parquet files now include finite `logP_<language>` scores alongside the `float32` probability columns. Token and POS ratio reports use log-probability differences for threshold comparisons, avoiding undefined ratios when two probabilities underflow to zero. Existing files without log scores remain readable and report their undefined pairs with a warning. Their lost probability information can be recovered by replaying the original saved IDs on the GPU.

```bash
python scripts/run_experiment.py --config configs/local_config.yaml --replay-saved-outputs
python scripts/annotate_outputs.py --config configs/local_config.yaml --workers 6
python scripts/plot_token_likelihood_ratios.py --config configs/local_config.yaml
python scripts/analyze_pos_likelihood_ratios.py --config configs/local_config.yaml
```

Use the original run config and model checkpoint. Replay verifies the selected Aya samples against `generated_outputs`, preserves the saved continuations, and reuses matching PCA/GMM caches. It rewrites token scores and offsets, so run deferred POS annotation afterward. The extra log columns increase token-level storage.

For a POS-only repair of existing scores, `annotate_outputs.py --repair-offsets` recomputes character spans using the original tokenizer and saved generated IDs on CPU, then aligns the POS tags to those spans. It preserves posterior values and token IDs. SentencePiece whitespace markers retain the following word's boundary, and verified byte pieces can share a decoded Unicode character span. Truly ambiguous spans keep the `no_offset` status.

The annotator prints per-language counts for `ok`, `no_offset`, `whitespace`, `unaligned` and other statuses. Whitespace-only spans are excluded from POS analysis and counted separately from non-whitespace spans that fail word alignment. Missing Stanza resources or tagging errors stop the affected partition before replacement. Use `--allow-unavailable-pos` to explicitly permit unavailable tags. The POS coverage CSV also includes `pos_status_counts` to distinguish resource failures from alignment exclusions. Stanza uses its default tokenizer/POS packages and includes required multiword-token processing.

With `download_missing_models: true`, Stanza refreshes `resources.json` before loading a language pipeline, under the existing download lock. This keeps model names and checksums consistent with the installed Stanza resource release after an environment upgrade. Existing matching model files are reused. With downloads disabled, resources remain local and unchanged. If a run reports older checksums for newly downloaded models or a missing model filename from an older release, retry with downloads enabled after updating the code.

### Diagnose prompt EOS boundaries and token-type inputs

Compare generation from the exact saved prompt IDs with generation after removing only their final tokenizer EOS ID. This GPU diagnostic loads one configured model and reads a few saved `generated_outputs` examples. It does not run PCA, GMM fitting, scoring, or annotation, and does not replace experiment results.

```bash
python scripts/diagnose_prompt_boundaries.py \
  --config configs/local_config.yaml \
  --model gptbase_dom_het3_1000mb --language ar --samples 10
```

By default it uses the config's generation settings, model runtime overrides, and per-model `use_token_type_ids` policy. Both conditions run one example at a time with the same per-example seed. The saved-input baseline is generated again; stochastic outputs need not reproduce the earlier batched run. Saved IDs must end with the tokenizer's EOS. The script also verifies that the current tokenizer and input-length setting reproduce the saved IDs. A mismatch stops the diagnostic rather than changing additional inputs.

To test whether tokenizer-provided `token_type_ids` affect the generated text, run:

```bash
python scripts/diagnose_prompt_boundaries.py \
  --config configs/local_config_rise_het3.yaml \
  --model gptbase_dom_het3_1000mb --language ar --samples 10 \
  --compare-token-types
```

This produces four conditions: `saved_prompt`, `saved_prompt_without_token_types`, `without_final_eos`, and `without_final_eos_without_token_types`. This explicit ablation overrides the configured input policy: its baseline preserves tokenizer-provided token-type IDs and its added conditions omit only that field. Setting the field to zeros is not equivalent to omitting it for GPT-2. Input IDs, attention masks, generation settings, and per-example seeds remain matched within each comparison. If the tokenizer does not emit token-type IDs, the script stops rather than inventing them. Metadata records the configured policy and the explicit diagnostic conditions. Compare each EOS format with and without token types before deciding which field policy matches the model's training. This flag changes only the diagnostic; use the per-model config setting for the main experiment.

Live messages and output summaries also count generated UNK IDs, including those hidden by `skip_special_tokens=True`, and report their fraction of all generated tokens. This distinguishes actual whitespace generation from repeated UNK tokens that disappear in the decoded surface text.

For a second comparison using greedy decoding and allowing immediate EOS, add `--greedy --min-new-tokens 0`. These overrides apply equally to both conditions; compare them separately from the default-settings diagnostic. `--max-new-tokens` and `--seed` are also available. The diagnostic preserves the model's generation EOS configuration, prints a warning if it omits the tokenizer EOS, and records both configurations for inspection.

Live messages show generated text with whitespace escapes. Outputs are saved under `<outputs.root_dir>/diagnostics/<model>/<language>/prompt_boundaries_<timestamp>/`: `generations.jsonl` contains original and regenerated text, exact input/output IDs and token strings, whitespace counts, and EOS termination; `summary.csv` compares blank-output and whitespace counts; `metadata.json` records the settings. Use `--results-dir` for archived model result folders or `--output-dir` for a new diagnostic directory. Existing diagnostic files are never overwritten. This test is intended for base-model configs with `use_chat_template: false`; it does not change the main pipeline's prompt formatting.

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
