# ClueProbe results

**To be released on Hugging Face.** Download the aggregate tables into `results/hub/` using the [download instructions](../README.md#downloads).

| Folder | Planned files |
| --- | --- |
| main-text | strict_metrics.json, paired_intervals.json |
| closed-main | analysis.json |
| closed-ladder-induce | metrics.csv, metrics.json (LADDER and INDUCE) |
| teacher608 | metrics.json, paired_statistics.json |
| mixed | analysis.json |
| j1-j5-j6 | groups.csv, paired.csv |
| y2-y3 | metrics.json |
| y4 | coverage.csv (coverage only) |
| star | metrics.json |

The tables summarize scored outputs. To recompute them, obtain the separate frozen inputs described in the [statistics guide](../docs/statistics.md). Write new reports to `outputs/` to keep the downloaded tables intact.
