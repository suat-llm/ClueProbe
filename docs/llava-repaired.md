# Repaired LLaVA-Video

This port reuses the verified repaired loader: restore all421 vision tensors, compare all named loaded checkpoint tensors, check finite values and tokenizer resizing, then validate the last-position-only logit projection. Generation keeps64 frames, greedy256 tokens, the original visual configuration, and staged vision/decoder GPU placement.

Install a separate environment using `environments/requirements-llava.txt`. The previous Transformers5.x recipe was obsolete. The repaired environment requires Transformers4.40.0.dev0 from the recorded commit and tokenizers0.15.2. Obtain the matching LLaVA source under upstream terms. The adapter checks every recorded upstream Python source hash against `02_ladder_induce/llava_repaired/upstream_source_hashes.json` before loading a model; a current upstream checkout may differ and is not silently accepted.

Prepare `RUN_ROOT/data/inference_jobs.jsonl` with the eight-field LADDER/INDUCE schema, plus relative video paths. This is a fresh-run adapter; do not mix the archived old8 rows with a new full run. The historical remaining6786 campaign is not imposed on newly supplied full manifests.

```bash
python scripts/get_answers.py --runner llava-repaired --root runs/llava \
  --model-path models/LLaVA-Video-7B-Qwen2 --llava-repo UPSTREAM_SOURCE \
  --gpu-index 0 --validate-only
python scripts/get_answers.py --runner llava-repaired --root runs/llava_smoke \
  --model-path models/LLaVA-Video-7B-Qwen2 --llava-repo UPSTREAM_SOURCE \
  --gpu-index 0 --smoke
```

For a full run, use a separate fresh run root with the canonical manifest and omit `--smoke` after inspecting smoke outputs. `--validate-only` checks routing/media paths and recorded upstream hashes; it does not load weights, verify actual GPU compatibility or run the expensive all-tensor equivalence checks. Those execute on actual loading. Empty, truncated or unknown-termination output is saved as technical_invalid and stops execution. No automatic re-generation or paid scoring occurs.

The package requires externally supplied weights, upstream source and checkpoint-specific upstream dependencies. All-tensor audits and the64-frame729-token feature checks are retained from the verified loader. The portable derivative has not been GPU-run during integration; it is not an assertion of end-to-end reproduction.
