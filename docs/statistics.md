# Offline statistics reproduction

## Y2/Y3 three-model INDUCE

```bash
python scripts/calculate.py --workflow y2y3 \
  --package datasets/statistics/final_judged_package.zip \
  --inventory datasets/statistics/n21_source_inventory.json \
  --output outputs/y2y3/reproduced.json
```

The inputs are the paired final scored package and its frozen inventory from the team's November 21 delivery. Public download: **To be released**. No private server location or raw answer is distributed in this repository. The package member layout must match the final delivery; a generation-only handoff is insufficient.

This entry is adapted from the actual final `prepare_n21.py`, not a newly guessed paper metric implementation. It verifies the package SHA, each model's judgment SHA, raw answer/row hashes, full unique key coverage, exceptional record sets and the published per-condition CSV numerators/denominators. It outputs the original six model/prompt aggregates, per-condition details and exceptional records; preserve this output as internal result data until release approval.

It reads existing judgments only: no model inference, API calls, retries or scoring campaigns. It requires only Python's standard library. JSON output has been compared against the unchanged original script on the frozen actual delivery and is identical. A wrong package hash is rejected. Output filenames must differ from the input package and inventory.

Workbook rendering is separate. The original Node renderer depends on `@oai/artifact-tool`; that dependency is not assumed to be publicly installable or included. This entry reproduces the statistics payload and checks published condition counts; it does not reproduce all paper figures or claim independent correctness of upstream judgments.

## Final paper tables

The owner-provided November 25 reproduction index now identifies the scripts and frozen inputs for MAIN/TEXT, closed models, teacher608, mixed SFT, STAR and paired comparisons. Portable final MAIN/TEXT, closed MAIN/TEXT, teacher608 and mixed-SFT entries are now available below. The final closed LADDER/INDUCE aggregation is documented separately below. Some historical scripts combine publishing with paid scoring; never execute an `--execute` recovery command to recompute a report.

`python scripts/calculate.py --workflow coverage ...` retains the structural generation audit. Coverage is not a semantic score.

## Final J1/J5/J6 paired comparison

Install `python -m pip install -r environments/requirements-statistics.txt` (or the package's `statistics` extra).

```bash
python scripts/calculate.py --workflow paired \
  --pairs-csv datasets/statistics/final_per_question_paired_audit.csv \
  --reference-summary datasets/statistics/final_paired_summary.json \
  --output-dir outputs/paired
```

Alternatively use `--input datasets/statistics/frozen_final_input.json` instead of `--pairs-csv`. The normalized input is the original owner's format; `--reference-summary` is optional in that mode. Draft inputs are rejected. Always use a fresh output directory.

The unchanged original metric definitions implement A-Acc, A-FR, G-Appr, G-FR, G-Hit, U-Ref, equal-class Avg, and normalized mutual information ES. Content metrics exclude missing references; behavior metrics retain eligible refusal responses. Paired denominators use only questions eligible in both conditions. Video clusters are resampled with replacement1000 times using seed20261103, with shared weights for both sides. Avg and ES are recomputed in each draw. The accumulation uses exact-count NumPy einsum rather than platform BLAS matrix multiplication; sampled weights and resulting statistical definitions are unchanged.

The per-question CSV route reconstructs those sufficient statistics, rejects conflicting repeated baseline records and duplicate/unpaired questions, and compares all group counts, metrics, paired differences and confidence intervals to the final owner's summary. This has passed on the actual final seven-row-revised delivery. Later loop-review reasons are retained as owner-supplied annotations, not recalculated. Exceptional-record token counts come from the supplied summary: this command does not independently re-audit the original generated token arrays, raw answer strings, judge API ledger or upstream score correctness.

Outputs include full-precision CSV audit tables and `paired_summary.json`. No observed paper scores are hardcoded as expected values in the source.

## Final STAR J2 language groups

```bash
python scripts/calculate.py --workflow star \
  --judgments datasets/statistics/base_and_guess_aware.jsonl datasets/statistics/mixed.jsonl \
  --replacement datasets/statistics/single_repair_judgment.jsonl \
  --replacement-raw datasets/statistics/single_repair_generation.jsonl \
  --reference-summary datasets/statistics/final_star_summary.json \
  --output outputs/star/statistics.json
```

This extracts the grouping/replacement logic from the actual final scripts without their server-side judging or workbook publishing side effects. It verifies the final summary's replacement-source hashes, unchanged question/reference routing, paired replacement answer and normal finish, then recomputes behavior counts, valid denominators, appropriate guesses and content hits for all six model/language groups. The final versioned answer replaces exactly its prior row; all other judgments remain unchanged. Duplicates, missing content scores, changed populations or differences from the final owner's counts/rates stop output.

The actual final scored delivery has passed this check. Prior generated token arrays, human labels and API ledger are not independently revalidated here. The original cap128 answer is kept in external historical records; the explicit single1024 replacement is not generalized into a new generation policy.

## Y4 Thinking completion coverage

```bash
python scripts/calculate.py --workflow y4-coverage \
  --pending datasets/statistics/pending_original.jsonl \
  --judged datasets/statistics/judged_y4.jsonl \
  --acceptance datasets/statistics/final_acceptance.json \
  --invalid-retries datasets/statistics/retry_invalid.jsonl \
  --reference-counts datasets/statistics/counts_by_condition.csv \
  --output-dir outputs/y4
```

This reproduces only the read-only coverage portion of the actual final verifier. It checks acceptance-bound pending/scored hashes, unique ordered source pairing, unchanged answers/routing/protocol/stage keys, valid stage-result schemas, excluded retry IDs/counts, and equality with the published condition CSV. It does not import the campaign's live judge, wait for a process, call an API, publish to a shared directory, or open a private SQLite billing ledger. A coverage match is not an independent financial/cache audit or verification of semantic correctness.

All actual data and computed outputs remain outside the public repository. Input download locations are To be released. Final closed LADDER/INDUCE, MAIN/TEXT and training table generators are described below.

## Final closed LADDER/INDUCE

```bash
python scripts/calculate.py --workflow closed-ladder-induce \
  --input datasets/statistics/snapshot_20261115T171917_674239Z \
  --out outputs/closed-ladder-induce --check
```

The December 17 owner bundle supplied the original worker and recovery sources plus an offline extraction of the final aggregation. The public entry uses Python's standard library and records source identities in [source_hashes.json](../metadata/source_hashes.json). It requires the frozen snapshot's 13 judged JSONL files under `judged/`. With `--check`, include the original `metrics.csv` and `summary.json` alongside them. Public input download is **To be released**.

The offline command checks input filenames, SHA-256, unique model/request keys and matching embedded references before calculating the table. It always checks the final CSV digest. With `--check`, it compares the CSV byte-for-byte and compares all 143 metric groups to the frozen summary. Outputs are `metrics.csv` and `metrics.json`. Use a separate output directory outside the snapshot.

The snapshot contains 7,993 records. Each model has 3,794 INDUCE records across video, swap and black conditions. LADDER contributes only the 405 archived GPT rows. Gemini LADDER and INDUCE's no-video condition are absent. The calculation preserves exclusions for technical failures, invalid judgments, conflicting historical judgments and missing references. Use each metric's own denominator. The `ALL` channel aggregate overlaps the per-channel groups. Induction judgments are automatic first-pass assessments.

This entry reads previously scored rows and does not run model inference, invoke the judge, or reconstruct runtime and billing fields.


## Final MAIN/TEXT and training reports

These ports use the owner-provided December 2 source-and-input bundle. Its manifest and every listed file are verified before calculation and checked again afterward. Inputs remain read-only; outputs require a fresh directory outside the frozen bundle. The source paths (normalized to ClueProbe), SHA-256 identities and port changes are in [final_statistics_ports.json](../metadata/final_statistics_ports.json). The bundle, judgments and generated result tables are **To be released**, and are not committed here.

Use a separate environment for the owner's verified Python 3.10.21 / NumPy 2.2.6 runtime:

```bash
python -m pip install -r environments/requirements-final-statistics.txt
python scripts/calculate.py --workflow final --report main-text \
  --bundle-root datasets/statistics/final-statistics-bundle \
  --output-dir outputs/final/main-text
python scripts/calculate.py --workflow final --report closed-main \
  --bundle-root datasets/statistics/final-statistics-bundle \
  --output-dir outputs/final/closed-main
python scripts/calculate.py --workflow final --report teacher608 \
  --bundle-root datasets/statistics/final-statistics-bundle \
  --output-dir outputs/final/teacher608
python scripts/calculate.py --workflow final --report mixed \
  --bundle-root datasets/statistics/final-statistics-bundle \
  --output-dir outputs/final/mixed
```

Add `--validate-only` to verify frozen sources and inputs without calculation or output creation. `--help` does not require NumPy. These commands read existing scores: they do not call judge APIs, import production workers, recover campaigns, or run GPU inference/training. HTML and workbook rendering are excluded.

The bundle retains its original project-relative layout: `SHA256SUMS.json` at the root, with the original Qwen MAIN/TEXT, teacher608, v11 judge and historical analysis project directories beneath it. Do not flatten or selectively edit this layout. This is a frozen-final-delivery reproduction route, not a general metric command accepting arbitrary new judgments.

- `main-text`: extracts the actual merged-dashboard analysis functions. The default expansion is the final 32B/Thinking pair with the frozen six-model history. It preserves strict row/source/protocol checks, the full/reference-complete/sensitivity views, unknown-reference rules and video-cluster bootstrap1000 seed20261031. It emits JSON metrics, paired intervals, quality, model configuration and source receipts. Historical delivery rendering and its receipt-derived display version are not reproduced.
- `closed-main`: preserves archive/member safety, row integrity checks and comparison with the frozen original54-metric summary. It emits CSV/JSON reports for closed MAIN/TEXT only. Financial narrative and historical publishing are excluded; neither closed LADDER nor INDUCE is implied.
- `teacher608`: uses the actual final scoring-summary script and extracted original v11 Wilson/metric helper. It preserves source-field, reference, run-signature, stored cache and ledger-consistency checks, as well as the original per-metric missing-reference handling. Unknown content is not silently converted into an incorrect answer. It reads local archived bookkeeping only; it does not verify a provider invoice or contact the provider. Paired statistics retain video-cluster1000 seed20261103.
- `mixed`: retains the actual MAIN/common-valid-pair/INDUCE/VideoMME definitions and source split, prompt-token, frame-grid and parser checks. The changed two-class P1 prompt is still marked as not a pure same-prompt weight comparison. Its source manifest and reports are written under the new output directory, never over the frozen input manifest.

Integration verification used the actual frozen inputs on Python3.9.6 / NumPy2.0.2, with that runtime recorded rather than represented as the owner's original runtime. MAIN/TEXT metrics, intervals, configuration and quality match archived values (integer/string values exact; float tolerance1e-12). The four available teacher608 CSVs other than paired p-values match byte-for-byte; paired differences are limited to floating-point last digits in the asymptotic p-value column within1e-12. All ten directly comparable mixed CSVs match byte-for-byte, including the three primary tables and per-question exports. The closed report verifies its original summary internally. This establishes offline calculation agreement, not independent semantic verification of the judge or a new model experiment.

Every successful run writes `portable_reproduction.json` with actual Python/NumPy versions, bundle identity and portable-source hashes. Keep calculated outputs private until the dataset/results release.
