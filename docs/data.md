# ClueProbe data layout

Run commands from the repository root. See [Downloads](../README.md#downloads) for the download commands. The benchmark Hub repositories are pending publication.

```text
datasets/
├── labels/
│   ├── main_eval_1721.jsonl     # MAIN and TEXT inputs
│   ├── main_references.jsonl    # join on sample_id after inference
│   ├── inference_jobs.jsonl     # 990 LADDER + 6,794 INDUCE requests
│   ├── induce_jobs.jsonl        # INDUCE subset, never append to the combined file
│   └── judge_reference.jsonl    # 2,887 question variants
├── videos/
│   ├── Charades_v1_480_mute/
│   ├── Ego4D_v2_540ss_mute/
│   ├── black.mp4                # fixed INDUCE control clip
│   └── Charades_v1_480/         # separate source for STAR and selected training runs
└── statistics/                  # archived inputs described in the statistics guide
```

1. Obtain [Charades](https://prior.allenai.org/projects/charades) and [Ego4D](https://ego4d-data.org/docs/start-here/) under their respective access conditions. Keep the licensed files local. Match the exact clips, resolution, filenames and audio treatment required by the benchmark. The source downloads alone do not provide this layout. The clip preparation manifest and original black control are pending release.
2. Keep labels and references separate from model inputs. Each MAIN/TEXT question has four fields. The MAIN runner resolves `video_relative_path` under `datasets/videos`. The manifest retains the historical entry `p23_14852` with a missing reference. Exclude it from reference-based scoring.
3. Follow the [run directory setup](../README.md#ladder-and-induce). LADDER/INDUCE inputs contain exactly `exp, sample_id, item, variant, question, video_file, prompt_id, input_mode`. Paths already start with `datasets/`, so the link inside each run must point to the **videos** directory. The no-video condition uses null. The black and swapped conditions require the specified media.
4. Check each input before inference. From the repository root, use the following commands after creating the links.

```bash
python tools/validate_manifest.py datasets/labels/inference_jobs.jsonl --media-root runs/qwen2b
python tools/validate_manifest.py datasets/labels/induce_jobs.jsonl --media-root runs/intern
```

The reference key is `(exp, sample_id, variant)`. A request also includes `prompt_id` and `input_mode`. Preserve these fields when exporting predictions. See the [runtime receipts](../docs/runtime-assets.md) and [scored bundle layout](../docs/statistics.md) for additional inputs.
