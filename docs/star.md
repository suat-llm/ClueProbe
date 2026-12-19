# STAR Prediction preparation

The actual STAR scripts now take an explicit writable root. Preparation has been run against the frozen existing inputs and all8 generated files match the original script byte-for-byte. No new videos were cropped or inference started during packaging.

```bash
python 04_supplementary/star/download_star.py --root runs/star
python 04_supplementary/star/extract_prediction.py --root runs/star
python 04_supplementary/star/prepare_star.py --root runs/star
python 04_supplementary/star/cut_clips.py --root runs/star --video-root datasets/videos/Charades_v1_480
```

Downloading is an explicit network operation. It obtains the frozen official validation source from the original STAR endpoint and verifies its expected byte count and SHA; a changed upstream file is rejected. The extraction command retains only Prediction question/answer/choice fields, not situation graphs. It refuses to replace an existing compact input. The validation source in an interrupted local download is not usable until the SHA check passes.

Before preparation, put the original `Charades_v1_train.csv`, `Charades_v1_test.csv`, `ternary_train.jsonl` and `ternary_dev.jsonl` in ROOT/raw/. They must be the frozen training split and actor metadata used by the experiment. The scripts exclude training and development videos and actors, then sample300 eligible questions with seed20261118. English text and literal Chinese template translations remain separate; references are never inserted into inference inputs.

Outputs: `ROOT/prepared/main_en.jsonl`, `main_zh.jsonl`, separate `references.jsonl`, selection, clip boundaries and exclusion/translation reports. Cropping uses exact start/end intervals, H264 CRF18/presetfast, no audio, two CPU workers and technical duration/frame/hash checks. It requires ffmpeg and ffprobe in PATH.

The report intentionally keeps manual clip/action review and delivery review pending. Technical checks do not certify that the answer action is outside the clip. Historical review decisions must come from the actual review records, not an automatically written passed flag. Full data/download rights and released benchmark inputs remain To be released.
