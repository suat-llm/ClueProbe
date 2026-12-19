# Teacher608 training deployment

`03_training/train_teacher608.py` ports the actual tail_v2_1 driver. It retains assistant-tail loss, BF16 AMP/full-loss equivalence, gradient checks, adapter and optimizer roundtrip checks, fixed optimizer/hyperparameters, split handling and versioned checkpoint signatures. It does not substitute a generic SFT implementation.

```bash
python scripts/get_answers.py --runner train-teacher608 \
  --run-root runs/teacher608 --evidence-root datasets/teacher608_evidence \
  --config configs/teacher608.json --model-path models/Qwen3-VL-8B-Instruct \
  --video-dir datasets/videos/Charades_v1_480_mute --gpu-index 0 --validate-only
```

Without `--validate-only` this starts real preprocessing and may train when the assigned GPU is idle. It restricts scheduling to the specified GPU; it never selects other cards. The checkpoint/environment must match the teacher608 processor protocol. The configuration records the original experiment; hardware selection is supplied explicitly.

Required run inputs: `data/canonical.jsonl`, `data/{binary,ternary}_{train,dev}.jsonl` for selected groups, and `runtime/cpu_preprocess_all608.json`. Required evidence root: `runtime/real_qwen_tail_validation_expandable.json`, `media_manifest_4090.json`, and the unchanged `supervised_tail_loss_candidate.py` used in equivalence validation. These files come from the frozen execution archive. Public data/evidence download is To be released; do not fabricate passed receipts. `--validate-only` only checks required file presence, not numerical equivalence or dataset semantics.

The cross-server CPU checker is the archived shared helper; it compares actual reprocessed input token counts and video grids against the frozen608 input audit before training. The driver separately checks exact608 coverage. All helper/config signatures remain recorded. A changed run requires new output directories. Original optional tail_v2 validation reuse is permitted only if every original hash/signature matches; otherwise the numerical gates run again.

Complete mixed P0/P1 and J1/J5/J6 deployment is still being integrated. This entry does not claim those training conditions are implemented by teacher608 or that GPU training was repeated during packaging.
