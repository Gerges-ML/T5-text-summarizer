# User Guide

## Install

Use Python 3.10 or later. From the repository root:

```bash
cd text_summarization
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

The first inference downloads the `t5-small` model from Hugging Face. CUDA is optional; the application falls back to CPU when no CUDA-capable device is available.

## Run the interface

```bash
python app.py
```

Open the Gradio URL shown in the terminal (default port: `7860`). Enter an English article with at least 20 words remaining after cleaning, or choose one of the built-in examples, then click **Summarize**. Generation controls are available in the parameters accordion.

The interface provides summary text, word/compression statistics, elapsed time, and ROUGE values. Since no reference-summary input is provided, the interface compares the summary with the source article; those ROUGE values are not a benchmark of summary quality. The language toggle affects presentation only; the model is intended for English input.

## Run reference-based evaluation

```bash
python app.py --evaluate --n-samples 10
```

This downloads or reuses the CNN/DailyMail 3.0.0 dataset, runs inference on the requested number of test examples, and reports ROUGE scores against their reference highlights. Dataset downloads can require substantial disk space and network time. The default sample count is configured in `config.py`.

## Configuration

```bash
SUMMARIZER_DEVICE=cpu python app.py
LOG_LEVEL=DEBUG python app.py
python app.py --port 7861
python app.py --share
```

`--share` creates a temporary public link. Do not submit sensitive text when using it.

## Tests

From `text_summarization/`, run:

```bash
python -m pytest -q
```

Tests for model-loading behavior require PyTorch and Transformers. The lightweight CI run installs only test/scoring dependencies and skips model-dependent cases.

## Troubleshooting

- **Model download fails:** check network access and available disk space; the checkpoint is fetched on first use.
- **Batch evaluation fails to load data:** check network access and dataset cache space. The interactive interface does not require the dataset.
- **Inference is slow:** CPU inference is supported but slower than CUDA.
- **Input is rejected:** the service requires at least 20 words. Inputs are truncated to 512 tokens before generation.
- **Arabic input produces poor results:** the interface toggle does not add Arabic model support; the configured model pipeline is intended for English.
