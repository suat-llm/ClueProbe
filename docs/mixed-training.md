# Mixed P0/P1 training and evaluation

The exact final training and evaluation workers are ported to one user-specified host. Private SSH adapter transfer and server-specific schedulers are not used. Numeric training settings, prompts, native video preprocessing, two-device placement, numerical equivalence, longest-example stress tests and adapter checks remain in the workers.

Prepare an external writable ROOT containing `config.json` (start from `configs/mixed_p0p1.json`) and the frozen data directory from the execution archive. Source files stay in the repository. The default command performs CPU-only validation: it can read/hash large weights and videos but never starts a worker, calls an API or acquires a GPU.

```bash
python scripts/get_answers.py --runner mixed-p0p1 --mode train \
  --root runs/mixed --model-path models/Qwen3-VL-8B-Instruct \
  --condition ternary --gpus 0 1 --train-videos datasets/videos/Charades_v1_480
```

Add `--execute` only to start real training after validation. Binary is a separate condition. The actual final worker requires two GPUs per training process and effective batch8; the template's stale single-GPU description was corrected without changing numeric hyperparameters. The port never selects other GPUs or changes model placement to fit resources. Assigned cards must be idle under the original memory/utilization thresholds; busy cards cause failure rather than another allocation.

Training inputs: `data/{binary,ternary}_{train,dev}.jsonl`, `data/train_media.json`, `data/model_hashes.json`, `data/old_cpu_lengths.json`. Exact split counts, unique questions, record IDs, video separation, original prompts, checkpoint and media hashes are checked. Keep the original input files unchanged. `--resume137` is optional and only applies to ternary with the complete same-run checkpoint137, `resume_review.json` and committed microsteps. Fresh training is the default; this is a deployment difference from the historical recovery campaign, explicitly recorded in the signature.

Evaluation example:

```bash
python scripts/get_answers.py --runner mixed-p0p1 --mode eval \
  --root runs/mixed --model-path models/Qwen3-VL-8B-Instruct \
  --condition ternary --kind main --gpus 0 --main-media datasets/videos
```

Use `--kind induce --induce-media PATH` or `--kind mme --mme-media PATH` as appropriate. MAIN/INDUCE require one assigned GPU, MME requires two. Each condition needs its completed training certificate and final adapter. Supply the frozen `data/{main,induce,mme}_inputs.jsonl`; INDUCE also needs routing, MME its answer key and exact official parser text. Sharding is explicit with `--shard`/`--shards`. Existing started/completed jobs are refused; no automatic retry.

The launcher writes a new per-job source/input/deployment freeze receipt on execution and refuses later changes. Those receipts replace private campaign source placement, not the actual frozen input content. The output statistics and checkpoint files remain outside Git. This port has not run on GPUs during integration; external runtime, weights and data/evidence access are still required.
