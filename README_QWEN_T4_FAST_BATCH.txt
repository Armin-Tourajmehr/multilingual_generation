Qwen T4 two-GPU patch with restored shared batch sizes

Overlay contains:
  configs/config.yaml
  src/pipeline.py
  src/modeling.py
  scripts/run_translation_model.py

The Qwen runtime overrides now match the project's shared batch sizes:
  wikipedia_batch_size: 8
  evaluation_batch_size: 8
  generation_batch_size: 4

Qwen remains 4-bit NF4 with device_map=auto, and max_input_tokens remains 256.
The single-model runner remains capped at 1000 samples per direction (2000 total).

Apply from the multilingual_generation project root:
  !unzip -o /kaggle/working/qwen_t4_fast_batch_overlay.zip -d /kaggle/working/multilingual_generation

Then run:
  !python scripts/run_translation_model.py --config configs/config.yaml --model qwen --samples-per-direction 1000

The higher Wikipedia/evaluation/generation batch sizes may use more VRAM. If an OOM occurs,
reduce the relevant Qwen override (especially generation_batch_size) while keeping the
4-bit model and multi-GPU device placement.
