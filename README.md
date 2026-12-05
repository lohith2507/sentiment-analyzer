# Social Media Sentiment Analyzer

Fine-tuned DistilBERT classifier for English social text (**positive**, **neutral**, **negative**), trained on YouTube comments and McDonald's reviews. Includes data cleaning, NLTK/VADER feature extraction, training with class-weighted loss, held-out evaluation, and a Gradio demo.

## Requirements

- Python 3.10+ (3.11 recommended)
- ~2 GB disk for the fine-tuned checkpoint under `models/`
- GPU optional — training and inference run on CPU; CUDA is used automatically when available
- On first feature build or Gradio prediction, NLTK downloads `vader_lexicon`, `punkt`, and `punkt_tab` into your local NLTK data dir (no manual step)

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Place the source CSVs at the repo root (they are gitignored):

- `YoutubeCommentsDataSet.csv` — columns `Comment`, `Sentiment` (`positive` / `neutral` / `negative`)
- `McDonald_s_Reviews.csv` — columns `review`, `rating` (`1 star` … `5 stars`)

### Label mapping

| Source | Raw value | Model label |
| --- | --- | --- |
| YouTube | `positive` / `neutral` / `negative` | same |
| McDonald's | 1–2 stars | `negative` |
| McDonald's | 3 stars | `neutral` (or dropped with `--drop-three-star`) |
| McDonald's | 4–5 stars | `positive` |

## Pipeline

Run every command below from the repo root with the virtual environment activated.

### 1. Clean data and build features

```bash
python build_features.py
```

Writes stratified `processed/train.csv`, `val.csv`, `test.csv`, and optional `train_features.csv`. Default split is 80/10/10 (train/val/test) with seed `42`. Useful flags: `--drop-three-star`, `--min-words` (default 2), `--skip-features`, `--output-dir` (default `processed/`).

### 2. Fine-tune DistilBERT

```bash
python -m src.train
```

Saves the best checkpoint under `models/sentiment-distilbert/`. Useful flags: `--epochs` (default 2), `--batch-size` (default 16), `--max-length` (default 192), `--base-model` (default `distilbert-base-uncased`), `--max-samples` for a quick smoke run on a subset, and `--no-class-weighting`. Both training sources are normalized the same way so the model cannot cheat by detecting which dataset a row came from.

Training reads `processed/train.csv` and `val.csv` (override with `--processed-dir`; if they are missing, the splits are built and saved there first), stops early after 2 epochs without validation improvement, and writes a `run_info.json` with the run settings and validation metrics next to the checkpoint (`--output-dir`, default `models/sentiment-distilbert/`).

### 3. Evaluate on the held-out test set

```bash
python -m src.evaluate
```

Reports per-class metrics, a confusion matrix, per-source accuracy/F1, and a majority-class baseline. Useful flags: `--test-path` (default `processed/test.csv`), `--model-dir` (default `models/sentiment-distilbert/`), `--batch-size` (default 32), and `--max-length` (default 192).

### 4. Launch the Gradio app

```bash
python app.py
```

Requires a trained model at `models/sentiment-distilbert/`.

Once it starts, open the local URL Gradio prints in the terminal (by default `http://127.0.0.1:7860`). If port 7860 is busy, Gradio picks the next free port and prints it.

To predict from Python without the UI (run from the repo root):

```python
from src.predict import SentimentPredictor

result = SentimentPredictor().predict("Loving the new update!")
# keys: sentiment, confidence, probabilities, features
```

`SentimentPredictor` loads `models/sentiment-distilbert/` by default; pass `model_dir=` to load a checkpoint saved elsewhere (for example a custom `--output-dir` from training) and `max_length=` (default 192) to change the token limit.

## Project layout

| Path | Role |
| --- | --- |
| `app.py` | Gradio UI for live predictions |
| `requirements.txt` | Python dependencies for training and the Gradio app |
| `build_features.py` | Cleaning, splits, and feature file |
| `src/data_loader.py` | Load, repair, normalize, and split data |
| `src/features.py` | NLTK/VADER text features |
| `src/train.py` | Fine-tuning with early stopping |
| `src/evaluate.py` | Test-set scoring |
| `src/predict.py` | Inference helper used by the app |

## Notes

- Feature extraction and the Gradio app call `ensure_nltk_data()` so lexicon/tokenizer assets download on first use.
- NLTK/VADER features are computed on the raw text so casing, punctuation, and emoji survive; DistilBERT inference uses the same `normalize_for_model` transform applied during training.
- Empty or whitespace-only input returns `neutral` with confidence `0.0` and skips the model call.
- `python app.py` launches Gradio locally (`share=False` by default); for a temporary public link, add `share=True` to the `demo.launch()` call in `app.py` (there is no command-line flag).
- `processed/` and `models/` are intentionally ignored; regenerate them locally after pulling.
- The first training run downloads the `distilbert-base-uncased` base weights from the Hugging Face Hub, so it needs internet access once; later runs reuse the local cache.
- `python app.py` and `python -m src.evaluate` both need a trained checkpoint in `models/`, so run `python -m src.train` first.
- Training on CPU works but is slow; use `--max-samples` for a quick check before committing to a full run.
