# System Architecture

The application is a small Python package organized by responsibility. `app.py` is the entry point; the UI and CLI both use `SummarizationService`, which coordinates inference and scoring.

## Request flow

```text
Gradio input or CLI request
          |
          v
SummarizationService
  - checks minimum input length
  - calls the summarizer
  - calculates ROUGE and compression statistics
          |
          v
Summarizer
  - cleans text and adds "summarize:" prefix
  - tokenizes (maximum 512 input tokens)
  - calls T5ForConditionalGeneration.generate()
  - decodes generated tokens
          |
          v
Rendered summary and statistics
```

## Components

- **Configuration (`config.py`):** central defaults for model name, maximum input length, generation parameters, evaluation size, UI settings, and logging.
- **Model loader (`models/model_loader.py`):** loads `T5Tokenizer` and `T5ForConditionalGeneration` from the Hugging Face model identifier and caches them in process memory.
- **Inference (`models/summarizer.py`):** owns tokenization, `torch.no_grad()` generation, timing, and decoding. It does not update model weights.
- **Service (`services/summarization_service.py`):** validates text, orchestrates summaries, calculates ROUGE, and lazily loads CNN/DailyMail for batch evaluation.
- **Interface (`interface/ui.py`):** constructs the Gradio Blocks interface, validates slider/input values, and renders results.
- **Utilities (`utils/`):** text cleaning, T5 prefixing, word counts, compression, score containers, interpretations, and logging.

## Model and data

The configured checkpoint is `t5-small`, loaded with `from_pretrained`. Inputs are cleaned and prefixed with `summarize:` before tokenization and are truncated at 512 tokens. Generation defaults include four beams, a maximum of 120 new tokens, length penalty 2.0, early stopping, and a no-repeat n-gram size of three. UI sliders can override selected generation values.

Normal interactive use does not load the CNN/DailyMail dataset. Batch evaluation requests the `cnn_dailymail` 3.0.0 test split and compares generated text with each example's `highlights`.

## Evaluation semantics

In the UI, the source article is used as the ROUGE reference because users do not provide a reference summary. These values are source-overlap indicators, not an independent measure of summary quality. Batch evaluation uses dataset highlights and is the appropriate path for reference-based evaluation.

## Runtime dependencies

PyTorch and Transformers provide inference; SentencePiece supports T5 tokenization; Gradio provides the interface; `rouge-score` computes metrics; and Datasets is used only by batch evaluation. CUDA is selected when available, with CPU as the fallback.
