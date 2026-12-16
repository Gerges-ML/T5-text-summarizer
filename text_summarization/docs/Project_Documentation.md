# Project Documentation

## Purpose and scope

This project accepts an English article and produces an abstractive summary with a pretrained T5 sequence-to-sequence model. It includes a Gradio interface and a command-line batch evaluator using CNN/DailyMail.

The repository does **not** train or fine-tune a model. `models/model_loader.py` loads the Hugging Face `t5-small` tokenizer and `T5ForConditionalGeneration` checkpoint. `models/summarizer.py` switches the model to inference mode through the loader and generates text with gradient computation disabled.

## Inference pipeline

1. The service validates that at least 20 words remain after text cleaning.
2. `utils/preprocessing.py` removes URLs, normalizes whitespace, removes characters outside its configured text/punctuation set, lowercases the text, and prepends `summarize:`.
3. `T5Tokenizer` tokenizes the input, truncating it to the configured maximum of 512 tokens.
4. `T5ForConditionalGeneration.generate()` creates output tokens using the configured beam count, output length, length penalty, early stopping, and no-repeat n-gram settings.
5. The tokenizer decodes the output. The service calculates word counts, compression, and ROUGE scores.

Model identifier, input length, generation defaults, UI settings, and evaluation batch size are defined in `config.py`. The device defaults to CUDA when PyTorch reports it is available, otherwise CPU; `SUMMARIZER_DEVICE` can override the selection.

## Evaluation

`SummarizationService.evaluate_batch()` lazily loads the CNN/DailyMail 3.0.0 test split and compares each generated summary with that sample's `highlights` reference using ROUGE-1, ROUGE-2, and ROUGE-L F1.

The interactive interface has no reference-summary field. It therefore scores the generated summary against the source article. Those numbers represent source overlap and should not be presented as a benchmark of summary quality. Benchmark claims should be based on a recorded run of the batch evaluator, including its sample count and configuration.

## Limitations

- This repository does not include fine-tuned weights or a training pipeline.
- Input is truncated at 512 tokens, so later content in long articles is not considered.
- The underlying checkpoint is intended for English text. The Arabic option is a limited UI presentation toggle, not Arabic summarization.
- ROUGE measures lexical overlap and does not verify factual accuracy.
- First-use inference requires downloading the model; batch evaluation additionally requires downloading the dataset.

## Main components

| Path | Responsibility |
|---|---|
| `app.py` | CLI argument parsing, UI launch, and batch-evaluation output |
| `config.py` | Model, generation, evaluation, UI, device, and logging configuration |
| `models/model_loader.py` | Loading and in-memory caching of tokenizer and model |
| `models/summarizer.py` | Tokenization, generation, and decoding |
| `services/summarization_service.py` | Validation, summarization orchestration, ROUGE, and dataset access |
| `interface/ui.py` | Gradio layout, input validation, and result rendering |
| `utils/` | Text preprocessing, metrics/results, and logging |
| `tests/` | Unit tests for project behavior |
