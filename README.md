# CRNN_Reader

An end-to-end Optical Character Recognition (OCR) project built with PyTorch using a **CRNN (Convolutional Recurrent Neural Network)** architecture trained with **CTC loss**. It includes scripts for training and CLI inference, plus a **FastAPI** web interface for uploading an image and predicting its text.

## Features

- **CRNN + CTC pipeline**: 6-layer CNN feature extractor, 2-layer bidirectional LSTM sequence model, and linear classifier trained with `CTCLoss`.
- **Greedy CTC decoder**: Collapses repeated characters and removes blank tokens at inference time.
- **Exact-match evaluation**: Tracks full-string validation accuracy and saves the best checkpoint automatically.
- **Web interface**: FastAPI + Jinja2 + Tailwind CSS upload UI with drag-and-drop and live image preview (`PNG`, `JPG`, `JPEG`, `WEBP`).
- **CLI prediction**: Run single-image inference directly from the terminal.
- **Reproducible environment**: Managed with `uv` (`pyproject.toml`, `uv.lock`, and `.python-version`).

## Project Structure

```text
CRNN_Reader/
├── app/
│   ├── main.py              # FastAPI server (GET /, POST /predict)
│   └── templates/
│       └── index.html       # Web UI template
├── data/                    # (gitignored) Training dataset
│   ├── images/              # Labeled image files
│   └── labels.csv           # CSV mapping filename -> text
├── models/                  # (gitignored) Saved model checkpoints
│   └── ocr_model.pth        # Trained PyTorch checkpoint
├── src/
│   ├── __init__.py
│   ├── dataset.py           # PyTorch Dataset and batch collate function
│   ├── model.py             # CRNN model definition
│   ├── predict.py           # Single-image CLI inference script
│   ├── train.py             # Training and validation loop
│   └── utils.py             # CTC greedy decoder and exact-match metric
├── .python-version          # Pinned Python version (3.12)
├── pyproject.toml           # Project metadata and dependencies
├── uv.lock                  # Locked dependency versions
└── README.md
```

## Architecture

Defined in [`src/model.py`](src/model.py):

1. **Input preprocessing**: Converted to 1-channel grayscale tensor and normalized with mean `0.5` and std `0.5`.
2. **CNN backbone**: Six `3x3` convolutional blocks (`1 -> 64 -> 128 -> 256 -> 256 -> 512 -> 512`) with ReLU activations, BatchNorm on the last two blocks, two `2x2` max pools, and two `(2, 1)` max pools.
3. **Sequence collapse**: Averages over the remaining height dimension and permutes `[B, C, W]` to `[B, W, C]`.
4. **RNN**: 2-layer bidirectional LSTM (`input_size=512`, `hidden_size=256`, `dropout=0.1`).
5. **Classifier**: Linear layer mapping `512 -> num_classes` (vocabulary size `+ 1` for the CTC blank token at index `0`).

## Requirements

- Python `>=3.12`
- [`uv`](https://docs.astral.sh/uv/) (recommended) or `pip`
- Optional CUDA-capable GPU for faster training (CPU works out of the box)

## Installation

### Using `uv` (recommended)

```bash
uv sync
```

### Using `pip`

```bash
python -m venv .venv
# Windows (PowerShell)
.venv\Scripts\Activate.ps1
# macOS / Linux
source .venv/bin/activate

pip install fastapi jinja2 numpy pandas pillow python-multipart requests scikit-learn torch torchvision tqdm uvicorn
```

## Dataset Format

To train the model, place your images inside `data/images/` and create `data/labels.csv` with `filename` and `text` columns:

```csv
filename,text
01.png,ABC123
02.png,XYZ789
```

> **Note:** `data/` and `models/*.pth` are ignored in `.gitignore`. All images in a batch must have the same dimensions, as `collate_fn` in [`src/dataset.py`](src/dataset.py) stacks tensors directly with `torch.stack`.

## Usage

Run all commands from the repository root so relative paths (`data/`, `models/`, and `src/`) resolve correctly.

### 1. Train the Model

```bash
uv run python src/train.py
```

Default configuration in [`src/train.py`](src/train.py):

| Parameter       | Value                  |
| --------------- | ---------------------- |
| Batch size      | `16`                   |
| Epochs          | `30`                   |
| Learning rate   | `1e-3` (Adam)          |
| Split           | 90% train / 10% val    |
| Random seed     | `42`                   |
| Gradient clip   | `5.0`                  |
| Minimum dataset | `20` labeled images    |
| Output path     | `models/ocr_model.pth` |

The checkpoint stores `model_state`, `char_to_idx`, and `idx_to_char`. The vocabulary is built automatically from the unique characters in `data/labels.csv`.

### 2. Predict from the CLI

```bash
uv run python src/predict.py path/to/image.png
```

### 3. Run the Web App

Make sure `models/ocr_model.pth` exists (either trained locally or downloaded from a release/storage location), then start the FastAPI server:

```bash
uv run uvicorn app.main:app --reload
```

Open `http://127.0.0.1:8000` in your browser, upload an image (`PNG`, `JPG`, `JPEG`, or `WEBP`), and click **Predict Text**.

#### Endpoints

- `GET /` — Renders the upload page.
- `POST /predict` — Accepts a multipart form file field named `file` and renders the page with the predicted text or an error message.

