# System Architecture

## Overview

The application follows a layered structure. `app.py` is the runtime entry point; the Gradio interface delegates summarization and evaluation operations to `SummarizationService`. Model loading and token generation remain isolated in the model layer.

## Request flow

```mermaid
flowchart TD
    A["Gradio input or evaluation command"] --> B["SummarizationService"]
    B --> C["Input validation and cleaning"]
    C --> D["Summarizer"]
    D --> E["T5 preprocessing: summarize: prefix"]
    E --> F["T5 tokenizer: max 512 tokens"]
    F --> G["Pretrained T5-small"]
    G --> H["generate() with decoding configuration"]
    H --> I["Decode generated tokens"]
    I --> J["Summary result"]
    J --> K["UI statistics / optional ROUGE"]
```

## Component responsibilities

| Component | Responsibility |
|---|---|
| `config.py` | Central model, generation, evaluation, interface, and logging defaults. |
| `models/model_loader.py` | Loads the tokenizer and pretrained model from Hugging Face and caches them in process memory. |
| `models/summarizer.py` | Prepares tokenized inputs, invokes generation without gradient calculation, and decodes output tokens. |
| `services/summarization_service.py` | Validates article length, coordinates inference, calculates ROUGE and compression statistics, and loads evaluation samples when requested. |
| `interface/ui.py` | Builds the Gradio Blocks interface, handles presentation language, validates UI values, and renders results. |
| `utils/` | Provides text preprocessing, word counting, metric helpers, result structures, and logging. |
| `app.py` | Parses runtime options and launches the interface or evaluation workflow. |

## Model execution

The configured model identifier is `t5-small`. The model loader calls `from_pretrained`, moves the model to the selected device, and sets evaluation mode. The inference wrapper applies the `summarize:` task prefix, tokenizes with truncation at 512 tokens, and calls `generate()` using the configured generation parameters.

The repository does not contain a training or fine-tuning pipeline. Model weights are not updated by this application.

## Evaluation paths

### Interactive interface

The interface reports summary and runtime statistics. Because users are not asked to provide a reference summary, the service uses the source article as the ROUGE reference. These scores indicate lexical overlap with the source and are not a reference-based summary benchmark.

### Batch evaluation

The batch evaluation path loads the CNN/DailyMail `3.0.0` test split and compares generated summaries with the corresponding `highlights` field. Results should always be reported with the sample count and evaluation configuration used.

## Runtime dependencies

- PyTorch and Transformers: model execution and generation.
- SentencePiece: T5 tokenizer backend.
- Gradio: interactive web interface.
- `rouge-score`: ROUGE calculation.
- Hugging Face Datasets: optional CNN/DailyMail batch evaluation.
- pytest: automated tests.

CUDA is selected when available; CPU is the fallback. Batch dataset access is not required to launch the interactive interface.
