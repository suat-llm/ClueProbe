# Collecting historical final statistics sources

The December 2 owner bundle supplied final MAIN/TEXT merged reports, closed MAIN/TEXT reports, teacher608 summaries and mixed-SFT comparisons. Their portable offline entries are documented in [statistics.md](statistics.md). The December 17 owner bundle supplied the original closed LADDER/INDUCE worker and recovery source, and an offline extraction of its final aggregation. The verified CLI is also documented in [statistics.md](statistics.md). Do not replace them with historical generic metrics or infer denominators from screenshots. Data/results already present in the execution archive do not substitute for the final calculation code.

The collection index retains the full original list for provenance and future internal source audits. Some historical workers combine summary functions with paid judge execution. Collection must read their source without importing or running them.

For the owner of the original projects:

```bash
python tools/collect_statistics_sources.py \
  --workspace-root ORIGINAL_PROJECTS_PARENT \
  --output-dir NEW_INTERNAL_SOURCE_PACKAGE
```

The workspace is the parent containing the original `clueprobe_qwen_main_text_20261104` and `clueprobe_train_teacher608_20261102` directories, not the public ClueProbe checkout. The output must be a fresh directory outside that workspace.

The tool copies only Python source for the indexed entry points and adjacent helpers, retains bytes and SHA, and lists missing or withheld files in `inventory.json`. It does not import collected modules, invoke SSH, execute recovery/`--execute` commands, read API key files, or collect raw data, model weights or result files. Known credential/private-key patterns and sensitive filenames are withheld. The output is an internal source-review bundle, not an automatically approved public release.

If imports depend on additional local helper trees, repeat `--include-directory PROJECT/RELATIVE_HELPER_DIRECTORY`. Paths must stay inside the supplied workspace; symlinked/outside source files are withheld. Third-party installed environments are excluded. Static discovery is not proof that every runtime dependency has been found. Exit code2 means a missing/withheld entry needs attention; the available source files and inventory are still collected.

Send the source package to the team’s readable shared directory and provide its location. Existing data/results need not be copied again. After source acquisition, integration must remove deployment/paid-publication side effects and validate the offline statistics against each frozen final delivery before claiming reproduction.
