# Integration status — 2026-12-19

| Component | Integrated | Remaining boundary |
|---|---|---|
| Qwen MAIN/TEXT | Actual 8350 core | GPU/model/environment validation; preserve per-model execution signatures |
| Qwen2B, Qwen8B, VideoLLaMA3 LADDER/INDUCE | Actual selected adapters | External manifests, identity receipts and pinned runtime |
| Official closed API | Portable offline-default adaptation | Official model IDs/account access and paid smoke not verified; not historically equivalent relay source |
| Three-stage judge | Frozen core, prompts, calibration/production utilities | Project 47 single-annotator reference traced; annotator identity/process not independently verified; induction human calibration not established |
| Teacher608 training / evaluation | Actual training driver parameterized; numerical/AMP/roundtrip gates retained; explicit assigned GPU | Frozen input/evidence bundle required; full GPU training not rerun |
| Thinking LADDER/INDUCE | Portable canonical wrapper, hash-checked public core and technical smoke acceptance CLI | Offline tests pass; exact environment/checkpoint and real GPU validation still required |
| InternVL/InternVideo supplemental | Portable CLI paths and strict EOS checks integrated | InternVL passed the three-sample RTX 4090 technical check and offline judge input export; live scoring, full-manifest inference and InternVideo GPU validation remain pending. See [supplemental.md](supplemental.md). |
| Repaired LLaVA | Extracted verified loader, restore421/all-tensor/equivalence checks, explicit paths and upstream source hashes | Fresh runs only; external exact LLaVA source and repaired Transformers runtime; GPU validation pending |
| STAR preparation | Explicit run/video roots; source SHA and manual-review boundary preserved | Eight output files match original preparation byte-for-byte; cropping not rerun |
| Mixed P0/P1 training and evaluation | Portable single-host launcher and original workers; canonical data/model checks; assigned GPUs only | Full original data/runtime needed; no GPU rerun; historical checkpoint137 recovery is explicit |
| J1 / J5 / J6 | Portable frozen-profile J1 training and evaluations; J5 reuses the Teacher608 driver with its own seed config | Archived frozen configs/data and confirmed adapters needed; MAIN human smoke gate retained; no GPU rerun |
| Scientific statistics | Y2/Y3, J1/J5/J6 paired, STAR, Y4 coverage, final eight-model MAIN/TEXT, closed MAIN/TEXT, closed LADDER/INDUCE, teacher608 and mixed-SFT offline statistics verified on frozen deliveries | Closed LADDER covers the 405 archived GPT rows; public data downloads and rendering remain separate; offline cache/ledger consistency is not invoice verification |

This is an integration branch in progress, not a complete scientific reproduction release. Missing deployment modules are not replaced by legacy generic runners. Original source and collected results stay outside the repository. Results remain To be released.

The earlier 20261118 candidate is not the source of final team execution claims. Copied infrastructure modules from it are structural validators and synthetic tests only.

## Layout verification · 2026-12-19

The numbered directories use the same public launchers. Launchers, tests and packaging import the shared `clueprobe` package. Set `CLUEPROBE_GPU_INDICES` when the Qwen runner needs physical GPU indices for UUID-based visibility. Source receipts preserve original hashes separately from modified public copies.

The four offline final reports were regenerated from the verified 167-file archive. The MAIN/TEXT metrics and paired intervals, both analysis reports, and Teacher608 metrics and paired statistics matched their reference files byte for byte. The closed LADDER/INDUCE check also matched the archived CSV and all 143 metric groups. These checks use previous judgments. They do not exercise model loading or paid APIs.
