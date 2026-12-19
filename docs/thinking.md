# Thinking LADDER / INDUCE

The wrapper uses the MAIN generator with ClueProbe identifiers and environment variables. It verifies the published source hash before use. This is separate from the later 32B-only placement patch.

Prepare a writable run root outside the source tree with `data/inference_jobs.jsonl` and its relative video paths: canonical 990 LADDER and 6794 INDUCE rows. References must stay separate. Supply the exact Qwen revision identified by the core, not a renamed or quantized checkpoint. All existing weights/config/tokenizer identity checks remain active.

```bash
python scripts/get_answers.py --runner thinking-induce --phase smoke \
  --root runs/thinking --model-path models/models--Qwen--Qwen3-VL-8B-Thinking/snapshots/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b --gpu-index 0 --validate-only
python scripts/get_answers.py --runner thinking-induce --phase smoke \
  --root runs/thinking --model-path models/models--Qwen--Qwen3-VL-8B-Thinking/snapshots/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b --gpu-index 0
python 02_ladder_induce/thinking/accept_smoke.py --root runs/thinking --model-path models/models--Qwen--Qwen3-VL-8B-Thinking/snapshots/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b
python scripts/get_answers.py --runner thinking-induce --phase results \
  --root runs/thinking --model-path models/models--Qwen--Qwen3-VL-8B-Thinking/snapshots/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b --gpu-index 0
```

GPU indices are assigned by the user; the adapter does not find or claim arbitrary idle GPUs. `--validate-only` checks canonical input, readable videos and checkpoint identity without loading a model. The original runtime package versions are enforced when executing. Generation retains 2048 tokens, BF16, SDPA, greedy decoding, native video preprocessing and seed20261104. The historical later4096 anomaly retry is not silently applied.

The acceptance command verifies all50 smoke records, exact protocol and actualEOS, final-answer extraction, input/timing/media audit fields. It is a technical gate, not human evaluation. Failed smoke does not enable full generation. Full and smoke outputs have distinct phase directories. Existing records undergo the original key/protocol/token audit on resume; a STOP receipt blocks restarting until diagnosis. An output/config/source change requires a new run directory.

Private server deployment receipts are replaced by explicit local model identity and frozen source/input hashes. This changes deployment protocol identity, so historical outputs are not imported. No GPU experiment was run during this packaging step.
