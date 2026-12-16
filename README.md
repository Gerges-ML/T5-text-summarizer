# T5 Text Summarizer

A Python application for abstractive summarization of English articles. It loads the Hugging Face `t5-small` checkpoint and generates summaries through a Gradio interface or a CNN/DailyMail evaluation command.

> **Training status:** This repository performs inference only. It does not fine-tune or train model weights. The model is loaded with `from_pretrained("t5-small")`, placed in evaluation mode, and used with gradient calculation disabled.

## What it does

- Cleans article text, adds T5's `summarize:` task prefix, and tokenizes up to 512 input tokens.
- Runs encoder-decoder generation with configurable beam search and length settings.
- Provides a Gradio interface with example articles and summary statistics.
- Calculates ROUGE-1, ROUGE-2, and ROUGE-L. In the interactive interface, the input article is used as the reference because no reference summary is requested; these values are overlap indicators, not a standalone measure of summary quality. Batch evaluation uses CNN/DailyMail reference highlights.
- Uses CUDA when available, otherwise CPU. The model and tokenizer load when the service is initialized and are cached for the process.

The interface includes a limited English/Arabic toggle. Arabic changes are presentation-only: the model and its input are English-focused, and some form labels remain in English.

## Requirements

- Python 3.10 or later
- Packages in [`text_summarization/requirements.txt`](text_summarization/requirements.txt)
- Internet access on first use to download the model; batch evaluation also downloads the CNN/DailyMail dataset

The requirements include PyTorch, Transformers, SentencePiece, Datasets, `rouge-score`, Gradio, and pytest tooling. CPU-only PyTorch installation options are available from the [official PyTorch instructions](https://pytorch.org/get-started/locally/).

## Install and run

Run commands from the application directory:

```bash
git clone https://github.com/Gerges-ML/T5-text-summarizer.git
cd T5-text-summarizer/text_summarization
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed by Gradio (port `7860` by default). The text input must contain at least 20 words after cleaning. The built-in examples can be selected from the dropdown; generated text is model- and runtime-dependent, so no fixed output is claimed here.

### Options

```bash
python app.py --port 7861
python app.py --evaluate --n-samples 10
SUMMARIZER_DEVICE=cpu python app.py
LOG_LEVEL=DEBUG python app.py
```

`--evaluate` runs inference on the requested number of CNN/DailyMail test examples and reports ROUGE scores against their reference highlights. This command downloads the dataset if it is not already cached. `--share` creates a temporary public Gradio link; use it only when the submitted text is suitable for public exposure.

## Model and implementation

The application uses `T5ForConditionalGeneration` and `T5Tokenizer` with the `t5-small` model identifier. The summarizer preprocesses text, prefixes it with `summarize:`, truncates tokenizer input at 512 tokens, calls `model.generate()`, and decodes the generated token IDs. Generation defaults are defined in `text_summarization/config.py`; the interface exposes selected parameters as sliders.

This project contains no training loop, fine-tuning script, checkpoint, or model weights. Do not interpret the example ROUGE values in older project notes as a reproducible benchmark; meaningful evaluation requires running the batch command with the current model and dataset.

## Tests and CI

From `text_summarization/`:

```bash
python -m pytest -q
```

The test suite covers preprocessing, validation, scoring, formatting, and error paths without downloading model weights. Tests that exercise model loading require PyTorch and Transformers. GitHub Actions runs syntax checks and the lightweight unit suite on pushes and pull requests without private credentials.

## Project layout

```text
text_summarization/
├── app.py
├── config.py
├── interface/       # Gradio UI and input validation
├── models/          # Model loading and inference
├── services/        # Summarization and dataset evaluation
├── utils/           # Preprocessing, metrics, logging
├── tests/
└── docs/
```

See [`docs/Project_Documentation.md`](text_summarization/docs/Project_Documentation.md), [`docs/System_Architecture.md`](text_summarization/docs/System_Architecture.md), and [`docs/User_Guide.md`](text_summarization/docs/User_Guide.md) for implementation and usage details. Licensed under [MIT](text_summarization/LICENSE).
