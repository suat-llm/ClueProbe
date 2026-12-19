# ClueProbe

**When should a video model answer, make a qualified guess, or refuse?** ClueProbe varies the visible evidence and the wording of a question to test whether a model chooses the right response and gets its content right.

![ClueProbe overview. Three examples show answerable, guessable and unanswerable questions. The lower panels compare prompt and video controls, judge response type and content, and use the diagnosis to guide fine-tuning.](assets/overview.png)

[Quick start](#quick-start) · [Downloads](#downloads) · [Experiments](#run-the-experiments) · [Scoring](#judge-model-answers) · [Statistics](#reproduce-the-statistics) · [Implementation status](docs/integration-status.md)

> **Preview under active development.** The code and synthetic examples are available now. The Hugging Face repositories are private during team review. Public access is pending. Some workflows also require archived execution records. The [integration checklist](docs/integration-status.md) distinguishes offline validation from GPU and API runs.

## Quick start

Use Python 3.10 or newer on Linux. Run all commands from the repository root. This first check uses synthetic inputs and requires neither a GPU nor an API key.

```bash
git clone https://github.com/suat-llm/ClueProbe.git
cd ClueProbe
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[statistics]'
python tools/validate_manifest.py tests/fixtures/inference_jobs.jsonl
python -m unittest discover -s tests -q
```

| Directory | Purpose |
| --- | --- |
| [00_shared](00_shared/clueprobe) | Input validation, prompt definitions and reference joins |
| [01_main_text](01_main_text/qwen) | Compare the same question with and without video |
| [02_ladder_induce](02_ladder_induce) | Constraint levels, misleading questions and visual controls |
| [03_training](03_training) | Teacher608, mixed prompting, adapter evaluation and supplementary training |
| [04_supplementary](04_supplementary) | InternVL, InternVideo and STAR Prediction |
| [05_evaluation](05_evaluation) | Judge prompts, calibration and scoring |
| [06_statistics](06_statistics) | Coverage, paired comparisons and final reports |

Keep model environments separate. Install a compatible PyTorch and CUDA build, then use the matching [requirements file](environments) in a fresh environment. For example, native Qwen uses `python -m pip install -r environments/requirements-qwen-native.txt`. Follow each model's version and source checks. The three launchers in [scripts](scripts) work across environments.

## Downloads

| Resource | Source | Destination relative to this checkout |
| --- | --- | --- |
| Questions and references | [suat-llm/ClueProbe-Labels](https://huggingface.co/datasets/suat-llm/ClueProbe-Labels) · private | `datasets/labels/` |
| Fine-tuned LoRA adapters | [suat-llm/ClueProbe-Adapters](https://huggingface.co/suat-llm/ClueProbe-Adapters) · private | `models/teacher608/` and `models/mixed/` |
| Aggregate tables | [suat-llm/ClueProbe-Results](https://huggingface.co/datasets/suat-llm/ClueProbe-Results) · private | `results/hub/` |
| Source videos | [Charades](https://prior.allenai.org/projects/charades) and [Ego4D](https://ego4d-data.org/docs/start-here/) | `datasets/videos/` |
| Base checkpoints | Upstream model repositories below | `models/` |

Follow each dataset's access terms. See [media layout and checks](docs/data.md) for the exact filenames, muted video versions and black control. Raw videos, training evidence and the original scored bundles are separate from the aggregate tables.

The [download script](scripts/download.py) creates only the requested destination and verifies each file against the checksums in this checkout. Run the preview without credentials or network access. The repository IDs are configured in [downloads.json](configs/downloads.json). During review, members with access must sign in using `hf auth login` before downloading. Other readers can run the offline preview and the synthetic tests.

```bash
python scripts/download.py all --dry-run
python -m pip install -U huggingface_hub
python scripts/download.py all
```

Select `labels`, `adapters` or `results` instead of `all` for a single download. The script skips verified files and stops if existing content differs. It does not download licensed videos or base checkpoints.

If adapter downloads stall with the default Xet transfer, retry over HTTP in Bash. The settings below apply only to this command.

```bash
HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=45 python scripts/download.py adapters
```

Download only the checkpoints needed for your experiment. MAIN and Thinking verify the snapshot directory and commit. Keep the Hugging Face cache layout for those models.

```bash
hf download Qwen/Qwen3-VL-8B-Thinking --cache-dir models --revision 92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b
hf download Qwen/Qwen3-VL-32B-Instruct --cache-dir models --revision 0cfaf48183f594c314753d30a4c4974bc75f3ccb
hf download Qwen/Qwen3-VL-2B-Instruct --local-dir models/Qwen3-VL-2B-Instruct
hf download Qwen/Qwen3-VL-8B-Instruct --revision 0c351dd01ed87e9c1b53cbc748cba10e6187ff3b --local-dir models/Qwen3-VL-8B-Instruct
hf download OpenGVLab/InternVL3_5-8B --local-dir models/InternVL3_5-8B
hf download OpenGVLab/InternVideo2_5_Chat_8B --local-dir models/InternVideo2_5-Chat-8B
hf download DAMO-NLP-SG/VideoLLaMA3-7B --local-dir models/VideoLLaMA3-7B
hf download lmms-lab/LLaVA-Video-7B-Qwen2 --local-dir models/LLaVA-Video-7B-Qwen2
```

For unpinned downloads, record the resolved revision. Check the [runtime requirements](docs/runtime-assets.md) before comparing against an archived experiment. Review upstream code before enabling remote model loading.

## Run the experiments

Run these Bash examples from the repository root after installing the relevant environment and staging the required assets. The paths below show where to put each input. Commands that depend on unreleased files will stop until those files are available. Use a separate writable run directory for each model and protocol. Keep references out of inference inputs.

### MAIN and TEXT

MAIN asks a question with a video. TEXT uses the same question without visual input. Compare P0 across both conditions. MAIN also supports P1, which explicitly allows uncertainty or refusal.

Place the 1,721-row question manifest at `datasets/labels/main_eval_1721.jsonl`. Each row contains only `sample_id`, `video_id`, `video_relative_path` and `question_zh`. The manifest preserves the archived row count. Sample `p23_14852` lacks a valid reference and must be excluded from reference-based scores. The 598 videos belong under `datasets/videos/Charades_v1_480_mute/` and `datasets/videos/Ego4D_v2_540ss_mute/`. This runner checks the Hugging Face snapshot layout and exact revision.

```bash
tag=Qwen3-VL-8B-Thinking
revision=92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b
qwen=(python scripts/get_answers.py --runner qwen-main-text
  --model-tag "$tag" --model-revision "$revision"
  --model-path "models/models--Qwen--$tag/snapshots/$revision"
  --input datasets/labels/main_eval_1721.jsonl --output-root outputs/qwen)

"${qwen[@]}" --exp MAIN --prompt P0 --dataset-root datasets/videos
"${qwen[@]}" --exp MAIN --prompt P1 --dataset-root datasets/videos
"${qwen[@]}" --exp TEXT --prompt P0
```

For a short run, add `--limit 3` and use a separate output root. Predictions go to `outputs/qwen/results/{MAIN,TEXT}/<model-tag>/`. For the larger checkpoint, set `tag=Qwen3-VL-32B-Instruct` and `revision=0cfaf48183f594c314753d30a4c4974bc75f3ccb` before constructing the array.

### LADDER and INDUCE

LADDER varies the constraints on a question across five levels. INDUCE tests misleading prompts and visual controls, including swapped video, black video and no video. Use the combined input-only manifest at `runs/qwen2b/data/inference_jobs.jsonl`. Resolve each non-null `video_file` relative to `runs/qwen2b/`. Prepare fresh run directories for the models you plan to use. The symbolic links preserve the recorded media paths without duplicating videos.

```bash
for name in qwen2b qwen8b videollama3 llava thinking closed intern; do
  mkdir -p "runs/$name/data"
  cp datasets/labels/inference_jobs.jsonl "runs/$name/data/"
  ln -s ../../datasets/videos "runs/$name/datasets"
done
python tools/validate_manifest.py runs/qwen2b/data/inference_jobs.jsonl --media-root runs/qwen2b
```

```bash
run=(python scripts/get_answers.py --runner qwen2b --root runs/qwen2b
  --model-path models/Qwen3-VL-2B-Instruct)
"${run[@]}" --validate-only
"${run[@]}" --smoke
```

Review `runs/qwen2b/smoke/`, then run `"${run[@]}"` to write the full predictions to `runs/qwen2b/results/`. For Qwen 8B and VideoLLaMA3, first supply the [checkpoint receipts](docs/runtime-assets.md) under each run's `data/` directory. Use the corresponding environment for each command. Remove `--smoke` after checking the sample outputs.

```bash
python scripts/get_answers.py --runner qwen8b-native --root runs/qwen8b \
  --model-tag Qwen3-VL-8B-Instruct --model-path models/Qwen3-VL-8B-Instruct --smoke
mkdir -p runs/videollama3/adapters
cp 02_ladder_induce/open_models/adapters/runner_a6000_snapshot.py runs/videollama3/adapters/
python scripts/get_answers.py --runner videollama3 --root runs/videollama3 \
  --model-path models/VideoLLaMA3-7B --smoke
```

For LLaVA, follow the [repaired loader workflow](docs/llava-repaired.md) to validate upstream sources and run the same conditions. Read the [official API guide](02_ladder_induce/closed_api/README.md) before any paid run.

#### Official API inference

Use a prepared run directory with the same `data/` and media layout. Set `GEMINI_MODEL` or `OPENAI_MODEL` to the exact model ID available to your account. These commands only validate the inputs.

```bash
python scripts/get_answers.py --runner closed-official --provider google \
  --model "${GEMINI_MODEL:?Set GEMINI_MODEL}" --run-root runs/closed \
  --output-root outputs/gemini --experiments LADDER INDUCE --validate-only
python scripts/get_answers.py --runner closed-official --provider openai \
  --model "${OPENAI_MODEL:?Set OPENAI_MODEL}" --run-root runs/closed \
  --output-root outputs/openai --experiments LADDER INDUCE --validate-only
```

For paid requests, supply `GEMINI_API_KEY` or `OPENAI_API_KEY` through the environment or hidden prompt. Replace `--validate-only` with `--execute --stage smoke` for a small batch. Use `--execute --stage pipeline` to reuse successful smoke requests and continue. Google receives video, while OpenAI receives sampled frames. Provider versions and preprocessing can affect comparability with archived runs.

### Supplementary INDUCE experiments

Use the 6,794-row INDUCE-only manifest. Each video path is relative to `--media-root`. The InternVL smoke test covers video/P0, video/P1 and no-video/P1.

```bash
python scripts/get_answers.py --runner intern-supplemental --model internvl \
  --model-path models/InternVL3_5-8B \
  --manifest datasets/labels/induce_jobs.jsonl \
  --media-root runs/intern --output-root outputs/internvl-smoke --smoke
```

For InternVideo, use `--model internvideo --model-path models/InternVideo2_5-Chat-8B` and a new output root on a two-GPU host. For full inference, remove `--smoke` and choose another fresh output root. See the [GPU requirements and acceptance checks](docs/supplemental.md).

For Thinking, stage the frozen inputs under `runs/thinking/` and use the exact checkpoint from the [Thinking guide](docs/thinking.md).

```bash
thinking=(python scripts/get_answers.py --runner thinking-induce
  --root runs/thinking --model-path models/models--Qwen--Qwen3-VL-8B-Thinking/snapshots/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b --gpu-index 0)
"${thinking[@]}" --phase smoke --validate-only
"${thinking[@]}" --phase smoke
python 02_ladder_induce/thinking/accept_smoke.py --root runs/thinking \
  --model-path models/models--Qwen--Qwen3-VL-8B-Thinking/snapshots/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b
```

After acceptance, run `"${thinking[@]}" --phase results`.

### STAR Prediction

Place `Charades_v1_train.csv`, `Charades_v1_test.csv`, `ternary_train.jsonl` and `ternary_dev.jsonl` in `runs/star/raw/`. Install FFmpeg and FFprobe. The first command downloads the official validation source.

```bash
python 04_supplementary/star/download_star.py --root runs/star
python 04_supplementary/star/extract_prediction.py --root runs/star
python 04_supplementary/star/prepare_star.py --root runs/star
python 04_supplementary/star/cut_clips.py --root runs/star --video-root datasets/videos/Charades_v1_480
```

The preparation step selects 300 questions after excluding training and development videos and actors. Review clip boundaries before inference. The English and Chinese inputs are `runs/star/prepared/main_en.jsonl` and `main_zh.jsonl`. Keep `references.jsonl` separate. The [STAR scripts](docs/star.md) cover preparation and cropping. The STAR statistics workflow consumes existing judgments.

### Fine-tuning and adapter evaluation

Start with the [Teacher608 split and evidence files](docs/training.md). The first command checks required files. Remove `--validate-only` to begin preprocessing and training on the assigned GPU. The second command checks a trained adapter against MAIN inputs. Remove `--check-inputs` to generate predictions.

```bash
python scripts/get_answers.py --runner train-teacher608 \
  --run-root runs/teacher608 --evidence-root datasets/teacher608_evidence \
  --config configs/teacher608.json --model-path models/Qwen3-VL-8B-Instruct \
  --video-dir datasets/videos/Charades_v1_480_mute --gpu-index 0 --validate-only

python scripts/get_answers.py --runner trained-evaluation --condition ternary \
  --model-path models/Qwen3-VL-8B-Instruct --adapter-path models/teacher608/ternary \
  --dataset-root datasets/videos --input datasets/labels/main_eval_1721.jsonl \
  --output-dir outputs/teacher608/ternary --gpu 0 --check-inputs
```

Use `--condition binary` with its corresponding adapter. For the unmodified checkpoint, use `--condition base` and omit `--adapter-path`. Give each condition its own output directory.

For [mixed P0/P1 training](docs/mixed-training.md), stage the frozen `data/` directory and copy `configs/mixed_p0p1.json` to `runs/mixed/config.json`. Training requires two assigned GPUs. Evaluation requires the completed training certificate and adapter.

```bash
python scripts/get_answers.py --runner mixed-p0p1 --mode train \
  --root runs/mixed --model-path models/Qwen3-VL-8B-Instruct \
  --condition ternary --gpus 0 1 --train-videos datasets/videos/Charades_v1_480
python scripts/get_answers.py --runner mixed-p0p1 --mode eval \
  --root runs/mixed --model-path models/Qwen3-VL-8B-Instruct \
  --condition ternary --kind main --gpus 0 --main-media datasets/videos
```

The mixed and J profile commands validate by default. Add `--execute` to each command when ready. Run the training stage to completion before evaluating a trained condition.

```bash
python scripts/get_answers.py --runner j-supplemental --profile j1-train \
  --root runs/j1 --model-path models/Qwen3-VL-2B-Instruct --gpu-index 0 \
  --training-videos datasets/videos/Charades_v1_480 --group ternary
python scripts/get_answers.py --runner j-supplemental --profile j6 \
  --root runs/j6 --model-path models/Qwen3-VL-8B-Instruct --gpu-index 0 \
  --media-root datasets/videos --model-manifest datasets/evidence/model_hashes.json
```

J5 uses the Teacher608 command with `--group ternary`, `--config configs/j5_teacher608.json` and its own run and evidence directories. Follow the [J1, J5 and J6 guide](docs/j-supplemental.md) for adapter hashes, frozen inputs and the three-answer review.

### Judge model answers

Join successful predictions with the matching version of the references. The following example exports judge inputs and prepares behavior prompts offline.

```bash
python tools/join_references.py --predictions outputs/internvl-smoke/smoke.jsonl \
  --references datasets/labels/judge_reference.jsonl \
  --format judge-v11 --output outputs/judge_input.jsonl
python scripts/eval.py --stage behavior --phase production \
  --input outputs/judge_input.jsonl --output outputs/behavior_prompts.jsonl
```

For live scoring, change the behavior output to `outputs/behavior.jsonl` and add `--execute --config 05_evaluation/provider_deepseek_official.json --max-requests 400`. This incurs API charges. Use actual behavior decisions for content scoring. The example below previews the next prompts offline.

```bash
python scripts/eval.py --stage content --phase production \
  --input outputs/judge_input.jsonl --behavior-file outputs/behavior.jsonl \
  --output outputs/content_prompts.jsonl
```

Use `--stage induction` and a separate output file for eligible INDUCE variants. Prompt exports alone do not contain scores.

### Reproduce the statistics

Use the corresponding frozen scored bundle (pending separately from summary tables) for each report. The commands below recompute the four final reports and verify the closed-model LADDER and INDUCE tables against the archived CSV and summary.

```bash
for report in main-text closed-main teacher608 mixed; do
  python scripts/calculate.py --workflow final --report "$report" \
    --bundle-root datasets/statistics/final-statistics-bundle \
    --output-dir "outputs/final/$report" || break
done
python scripts/calculate.py --workflow closed-ladder-induce \
  --input datasets/statistics/snapshot_20261115T171917_674239Z \
  --out outputs/closed-ladder-induce --check
```

See the [statistics guide](docs/statistics.md) for paired comparisons, STAR language groups, Y2/Y3 scores and Y4 coverage. Coverage counts completed requests. Only scored records support accuracy analysis.

## Results and provenance

**To be released.** The planned tables cover MAIN/TEXT, LADDER/INDUCE, fine-tuning comparisons and supplementary experiments. The [results index](docs/results.md) describes the files. Refer to the [source receipts](metadata/source_hashes.json), [statistics ports](metadata/final_statistics_ports.json) and [third-party notices](THIRD_PARTY_NOTICES.md) when reporting a reproduction.
