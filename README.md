# ComputerVisionProject

This repository contains our implementation of a CAPTCHA solver for the final project.

## 1) Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Tested with Python 3.10+

## 2) Download the provided dataset (cv_dataset)

Place the provided dataset under `data/cv_dataset` with this layout:

```text
data/
  cv_dataset/
    part2/
      train/
        images/            # PNG/JPG files
        labels.json        # required
      val/
        images/
        labels.json        # required
      test/
        images/            # no labels.json (unlabeled)
    part3/
      test/
        images/
    part4/
      test/
        images/
```

If `labels.json` is missing for train/val, loaders will error.

## 3) Configure paths and options in .env

All entrypoints load environment variables via `python-dotenv`. Create a `.env` file at the repo root, e.g.:

```bash
# dataset roots
PROVIDED_ROOT=./data/cv_dataset
SYNTH_ROOT=./data/synth_dataset

# training runtime
BATCH_SIZE=80
NUM_WORKERS=8
LOG_INTERVAL=200
CKPT_DIR=./checkpoints
```

## 4) Generate synthetic data (synth_dataset)

Writes synthetic CAPTCHAs to `SYNTH_ROOT`.

```bash
python data/generator.py
```

You can tune synthesis parameters in `data/generator.py`:

- Counts: `NUM_TRAIN`, `NUM_VAL`
- Canvas size: `W`, `H`
- Fonts/augmentations/probabilities

By default it mixes augmented real images (from `PROVIDED_ROOT/part2`) with fully synthetic ones and writes labels to `SYNTH_ROOT/part4/{train,val}/labels.json`.

## 5) Train the model

```bash
python model/training.py
```

Training loads both: `PROVIDED_ROOT/part2/{train,val}` and `SYNTH_ROOT/part4/{train,val}` and uses the combined loader by default. Checkpoints are saved to `CKPT_DIR` as `model_step{global_step}.pt`.

Resume behavior: the script attempts to resume from `${CKPT_DIR}/model_step472500.pt` (our best model so far) if present. To start fresh, either remove that file or set a different `CKPT_DIR` (or edit `resume_path` in `model/training.py`).

## 6) Evaluate on the validation set

```bash
python model/val_set_evaluation.py
```

This prints item count, average CTC loss, exact-match accuracy, and Levenshtein Error Rate (LER). It loads the checkpoint from `${CHECKPOINT_ROOT}/model_step472500.pt` by default; set `CHECKPOINT_ROOT` in `.env` or edit the path inside the script.

## 7) Predict unlabeled test sets and export JSON

```bash
python model/eval_unlabelled.py
```

Reads from `${PROVIDED_ROOT}/{part2,part3,part4}/test/images` and writes per-part JSON to `${EVAL_OUT_DIR}`:

- `predictions_part2.json`
- `predictions_part3.json`
- `predictions_part4.json`

The format matches the training labels schema (with empty annotations by default for inference).
