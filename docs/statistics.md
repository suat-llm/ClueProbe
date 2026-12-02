# Offline statistics reproduction

## Y2/Y3 three-model INDUCE

```bash
python scripts/calculate.py --workflow y2y3 \
  --package /path/to/final_judged_package.zip \
  --inventory /path/to/n21_source_inventory.json \
  --output outputs/y2y3/reproduced.json
```

The inputs are the paired final scored package and its frozen inventory from the team's November 21 delivery. Public download: **To be released**. No private server location or raw answer is distributed in this repository. The package member layout must match the final delivery; a generation-only handoff is insufficient.

This entry is adapted from the actual final `prepare_n21.py`, not a newly guessed paper metric implementation. It verifies the package SHA, each model's judgment SHA, raw answer/row hashes, full unique key coverage, exceptional record sets and the published per-condition CSV numerators/denominators. It outputs the original six model/prompt aggregates, per-condition details and exceptional records; preserve this output as internal result data until release approval.

It reads existing judgments only: no model inference, API calls, retries or scoring campaigns. It requires only Python's standard library. JSON output has been compared against the unchanged original script on the frozen actual delivery and is identical. A wrong package hash is rejected. Output filenames must differ from the input package and inventory.

Workbook rendering is separate. The original Node renderer depends on `@oai/artifact-tool`; that dependency is not assumed to be publicly installable or included. This entry reproduces the statistics payload and checks published condition counts; it does not reproduce all paper figures or claim independent correctness of upstream judgments.

## Remaining paper tables

The owner-provided November 25 reproduction index now identifies the scripts and frozen inputs for MAIN/TEXT, closed models, teacher608, mixed SFT, STAR and paired comparisons. Their portable implementations are still being integrated. Some historical scripts combine publishing with paid scoring; never execute an `--execute` recovery command to recompute a report.

`python scripts/calculate.py --workflow coverage ...` retains the structural generation audit. Coverage is not a semantic score.

## Final J1/J5/J6 paired comparison

Install `python -m pip install -r environments/requirements-statistics.txt` (or the package's `statistics` extra).

```bash
python scripts/calculate.py --workflow paired \
  --pairs-csv /path/to/final_per_question_paired_audit.csv \
  --reference-summary /path/to/final_paired_summary.json \
  --output-dir outputs/paired
```

Alternatively use `--input /path/to/frozen_final_input.json` instead of `--pairs-csv`. The normalized input is the original owner's format; `--reference-summary` is optional in that mode. Draft inputs are rejected. Always use a fresh output directory.

The unchanged original metric definitions implement A-Acc, A-FR, G-Appr, G-FR, G-Hit, U-Ref, equal-class Avg, and normalized mutual information ES. Content metrics exclude missing references; behavior metrics retain eligible refusal responses. Paired denominators use only questions eligible in both conditions. Video clusters are resampled with replacement1000 times using seed20261103, with shared weights for both sides. Avg and ES are recomputed in each draw. The accumulation uses exact-count NumPy einsum rather than platform BLAS matrix multiplication; sampled weights and resulting statistical definitions are unchanged.

The per-question CSV route reconstructs those sufficient statistics, rejects conflicting repeated baseline records and duplicate/unpaired questions, and compares all group counts, metrics, paired differences and confidence intervals to the final owner's summary. This has passed on the actual final seven-row-revised delivery. Later loop-review reasons are retained as owner-supplied annotations, not recalculated. Exceptional-record token counts come from the supplied summary: this command does not independently re-audit the original generated token arrays, raw answer strings, judge API ledger or upstream score correctness.

Outputs include full-precision CSV audit tables and `paired_summary.json`. No observed paper scores are hardcoded as expected values in the source.

## Final STAR J2 language groups

```bash
python scripts/calculate.py --workflow star \
  --judgments /path/to/base_and_guess_aware.jsonl /path/to/mixed.jsonl \
  --replacement /path/to/single_repair_judgment.jsonl \
  --replacement-raw /path/to/single_repair_generation.jsonl \
  --reference-summary /path/to/final_star_summary.json \
  --output outputs/star/statistics.json
```

This extracts the grouping/replacement logic from the actual final scripts without their server-side judging or workbook publishing side effects. It verifies the final summary's replacement-source hashes, unchanged question/reference routing, paired replacement answer and normal finish, then recomputes behavior counts, valid denominators, appropriate guesses and content hits for all six model/language groups. The final versioned answer replaces exactly its prior row; all other judgments remain unchanged. Duplicates, missing content scores, changed populations or differences from the final owner's counts/rates stop output.

The actual final scored delivery has passed this check. Prior generated token arrays, human labels and API ledger are not independently revalidated here. The original cap128 answer is kept in external historical records; the explicit single1024 replacement is not generalized into a new generation policy.

## Y4 Thinking completion coverage

```bash
python scripts/calculate.py --workflow y4-coverage \
  --pending /path/to/pending_original.jsonl \
  --judged /path/to/judged_y4.jsonl \
  --acceptance /path/to/final_acceptance.json \
  --invalid-retries /path/to/retry_invalid.jsonl \
  --reference-counts /path/to/counts_by_condition.csv \
  --output-dir outputs/y4
```

This reproduces only the read-only coverage portion of the actual final verifier. It checks acceptance-bound pending/scored hashes, unique ordered source pairing, unchanged answers/routing/protocol/stage keys, valid stage-result schemas, excluded retry IDs/counts, and equality with the published condition CSV. It does not import the campaign's live judge, wait for a process, call an API, publish to a shared directory, or open a private SQLite billing ledger. A coverage match is not an independent financial/cache audit or verification of semantic correctness.

All actual data and computed outputs remain outside the public repository. Input download locations are To be released. Remaining MAIN/TEXT, closed-model and training table generators still need integration; the offline entries above are not a replacement for them.

## Remaining source acquisition

See [source-only collection instructions](missing-statistics-sources.md) for the remaining original generators. The helper never executes collected code. Actual integration waits for those sources and their local dependencies.
