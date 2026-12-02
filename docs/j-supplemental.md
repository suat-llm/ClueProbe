# J1 / J5 / J6 supplemental conditions

`python scripts/get_answers.py --runner j-supplemental --help` provides the frozen-profile launcher. Default is offline CPU validation only. Add `--execute` to start the selected worker. Use a fresh external writable directory with the original frozen input/config files; dataset download is To be released. Only the explicitly assigned `--gpu-index` is considered. Conditions are not automatically queued on other users' cards.

## J1 2B training

```bash
python scripts/get_answers.py --runner j-supplemental --profile j1-train \
 --root runs/j1 --model-path models/Qwen3-VL-2B-Instruct --gpu-index 0 \
 --training-videos datasets/videos/Charades_v1_480 --group ternary
```

Supply the canonical `freeze.json`, `weights_ready.json`, `training_media.json`, and the exact binary/ternary train/dev files in ROOT/data/. The profile verifies original frozen input hashes, checkpoint and media hashes. Original546/62 splits,608 preprocessing,2FPS input construction, assistant-tail objective, numerical/longest-example gates, BF16, optimizer, seed and138 steps remain in the worker. No new training was executed during integration.

## J1 / J5 / J6 MAIN evaluations

```bash
python scripts/get_answers.py --runner j-supplemental --profile j6 \
 --root runs/j6 --model-path models/Qwen3-VL-8B-Instruct --gpu-index 0 \
 --media-root datasets/videos --model-manifest datasets/evidence/model_hashes.json
```

Profiles: `j1-base`, `j1-binary`, `j1-ternary`, `j5`, `j6`. Each root must contain that profile's exact `freeze.json`, `config.json`, `main_inputs.jsonl` and `main_media.json` from the archive. Frozen source identities are checked against archived hash receipts; the newly executed portable sources get a separate protocol identity. Path overrides do not modify the original config file or its frozen hash. The explicit model manifest must be the checkpoint's frozen per-file SHA registry, not values generated merely to accept a different model.

Trained conditions additionally require `--adapter-path`, `--adapter-sha256` and `--adapter-config-sha256` from confirmed completed training artifacts. Base and J6 conditions reject adapters. J1 retains its original2FPS processing; J5/J6 retain native processor calls. J6's three examples come from its frozen config; the config contains actual benchmark data and is not replaced by made-up public examples or uploaded here.

The original first-three-record human smoke review gate remains: the worker saves `smoke_ready.json` and waits for a reviewer-created `smoke_approved.json` with the matching `raw_sha256`. This port does not auto-approve it. Supply an approval only after inspecting the three actual answers; an input-validation pass is not approval. Full generation preserves technical-invalid rows and does not start paid judging.

## J5 training reuse

The archived J5 `train_lora.py` is byte-identical to teacher608's actual tail_v2_1 driver; this was checked before reusing the port. Run `--runner train-teacher608 --group ternary --config configs/j5_teacher608.json` with the other required teacher608 arguments and the J5 evidence bundle. The independent seed20261103 is preserved. J5 is not a generic replacement for the distinct2B J1 processor/training path.

All original annotations, few-shot examples, model artifacts, private paths and results stay outside this code release. GPU end-to-end compatibility remains to be verified with the exact original environments.
