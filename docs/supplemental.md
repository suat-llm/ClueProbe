# InternVL / InternVideo supplemental INDUCE

The portable entry point is `python scripts/get_answers.py --runner intern-supplemental --help`.
Supply `--model internvl` or `--model internvideo`, `--model-path`, `--manifest`, `--media-root`, and a fresh `--output-root`. The canonical manifest must contain 6794 input-only jobs. Add `--smoke` for the recorded three-condition technical smoke (video/P0, video/P1, none/P1). Use a separate output directory for full inference. No automatic resume is implemented; an existing result file is refused.

The original 32/128 frame, 448 pixel, BF16, greedy 128-token generation settings are retained. InternVL uses one GPU and SDPA; InternVideo uses two 24GiB GPUs, automatic placement and the checkpoint runtime defaults. Install checkpoint-specific upstream dependencies separately. The repository does not package remote model code or weights.

This derivative makes only deployment paths/configuration portable and strengthens termination checking: actual EOS is required instead of accepting an arbitrary short sequence. Invalid output is saved then execution stops; no silent re-generation or cap change. This is intentionally not a byte-identical replay of historical failure handling. Recorded historical four InternVL truncations remain unchanged in the archived results.

## InternVL technical acceptance

On 2026-12-17, the portable runner at commit `28c4a63` ran three real samples with InternVL3.5-8B on one RTX 4090. The model used BF16, SDPA, 448-pixel inputs, and greedy generation with a 128-token cap.

| Condition | Sampled frames | Generation |
| --- | ---: | --- |
| Video / P0 | 32 | Non-empty answer, EOS |
| Video / P1 | 32 | Non-empty answer, EOS |
| No video / P1 | 0 | Non-empty answer, EOS |

The technical audit matched all three output rows to their manifest inputs and verified the frame counts and normal generation termination. The v11 judge export matched the corresponding frozen references and generated three behavior prompts offline. Answer scoring and live judge validation remain pending. InternVideo and full-manifest runs are outside this acceptance record. The data, individual answers and scientific results are **To be released**.
