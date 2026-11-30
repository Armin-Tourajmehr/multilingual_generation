Qwen3-8B 4-bit / multi-GPU compatibility patch

This patch contains three complete files from the current
multilingual_generation-updated project snapshot:

  src/pipeline.py
  src/modeling.py
  scripts/run_translation_model.py

Apply by extracting the path-preserving overlay ZIP into the
multilingual_generation project root and allowing the three files to
overwrite the existing files.

What changed:
- Qwen loads with BitsAndBytes NF4 4-bit and device_map="auto".
- Other model loading behavior remains on the original single-device path.
- Input tensors are placed on the model input-embedding device.
- PCA/GMM masking and posterior gathering now move indices to the device of
each hidden-state layer, then transfer selected vectors to the PCA device.
- The replay/gather path also supports hidden states spread across GPUs.
- Qwen's quantization mode is included in the PCA cache fingerprint so
full-precision and quantized PCA caches are not mixed.
- The single-model runner defaults to 1000 samples per direction and rejects
values above 1000, limiting the two-direction run to at most 2000 outputs.

Before running in Kaggle:
  !pip install -q bitsandbytes accelerate

Then:
  !python scripts/run_translation_model.py --config configs/config.yaml --model qwen --samples-per-direction 1000

Validation performed here:
- Python syntax compilation passed for all three files.
- Full pytest collection could not run in this environment because project
  dependencies (including transformers, pyarrow, tokenizers, and datasets) are
  not installed here. This patch has not been executed on the user's Kaggle GPU.
