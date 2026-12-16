<div align="center">

<img src="assets/banner.svg" alt="T5 Text Summarizer" width="100%">

[![CI](https://github.com/Gerges-ML/T5-text-summarizer/actions/workflows/ci.yml/badge.svg)](https://github.com/Gerges-ML/T5-text-summarizer/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Transformers](https://img.shields.io/badge/Hugging%20Face-Transformers-FFD21E?logo=huggingface&logoColor=black)
![Gradio](https://img.shields.io/badge/UI-Gradio-F97316)
![License](https://img.shields.io/badge/License-MIT-green)

**A modular English summarization app built around a pretrained T5-small model,<br>with a web UI, tunable decoding and ROUGE evaluation.**

[Demo](#interface) · [Architecture](#architecture) · [Engineering decisions](#engineering-decisions) · [Quick start](#quick-start)

</div>

## Problem and solution

**Problem:** long articles take time to read, and a model call in a notebook is hard to reuse, test or evaluate.

**Solution:** an application that wraps the model in clear layers: input validation, preprocessing, inference, scoring and presentation. It runs as a Gradio web app or as a command-line batch evaluator.

> **Scope:** this project runs inference with the pretrained [`t5-small`](https://huggingface.co/google-t5/t5-small) checkpoint. It does not fine-tune the model.

## Interface

![Gradio interface with an example article loaded and generation parameters open](assets/ui.png)

<sub>Input view with a built-in example loaded, before summarization.</sub>

## Features

| Feature | Details |
|---|---|
| Abstractive summarization | Beam-search generation with T5 |
| Tunable decoding | Output tokens, beam width, length penalty, n-gram repetition |
| Evaluation | ROUGE-1, ROUGE-2 and ROUGE-L, including batch runs on CNN/DailyMail |
| Input guardrails | Minimum length check, parameter range checks, escaped HTML output |
| Device selection | CUDA when available, otherwise CPU |
| Testable design | Injectable components and lazy imports of heavy dependencies |

## Architecture

```mermaid
flowchart LR
    UI["Gradio UI<br>interface/"] --> S["SummarizationService<br>services/"]
    CLI["CLI evaluation<br>app.py"] --> S
    S --> M["Summarizer<br>models/"]
    M --> P["Preprocessing<br>utils/"]
    M --> T5[("T5-small<br>Hugging Face")]
    S --> R["ROUGE scoring"]
    S -.batch only.-> D[("CNN/DailyMail")]
```

**Request flow:** validate → clean → add `summarize:` prefix → tokenize (up to 512 tokens) → generate → decode → score → render.

More detail: [System architecture](text_summarization/docs/System_Architecture.md) · [Project documentation](text_summarization/docs/Project_Documentation.md) · [User guide](text_summarization/docs/User_Guide.md)

## Engineering decisions

| Decision | Why it matters |
|---|---|
| A service layer between the UI and the model | The web app and the CLI share one workflow |
| `Summarizer` and the service accept injected dependencies | Orchestration can be tested with mocks, without downloading a model |
| Heavy libraries are imported lazily | Lightweight tests run without PyTorch in CI |
| Tokenizer and model are cached in memory | Weights load once per process |
| Validation lives outside Gradio callbacks | `InputValidator` is testable on its own |
| Settings are centralized in `config.py` | Defaults change in one place |

### Trade-offs and next steps

| Current behaviour | Impact | Next step |
|---|---|---|
| Input is truncated at 512 tokens | Later parts of long articles are ignored | Chunk and combine summaries |
| Text is lowercased before inference | Capitalization cues are lost | Compare ROUGE with and without lowercasing |
| The UI scores output against the source text | Measures overlap, not summary quality | Accept an optional reference summary |
| Pretrained weights only | Not adapted to a specific domain | Add a reproducible fine-tuning pipeline |

## Quick start

```bash
git clone https://github.com/Gerges-ML/T5-text-summarizer.git
cd T5-text-summarizer/text_summarization

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python app.py                    # open http://localhost:7860
```

The first run downloads the model from Hugging Face.

| Task | Command |
|---|---|
| Force CPU (Linux / macOS) | `SUMMARIZER_DEVICE=cpu python app.py` |
| Use another port | `python app.py --port 7861` |
| Evaluate on 10 test articles | `python app.py --evaluate --n-samples 10` |
| Run tests | `python -m pytest -q` |

## Evaluation and testing

Batch evaluation compares generated summaries with the CNN/DailyMail `3.0.0` reference highlights. No benchmark score is published here yet.

The test suite has 169 tests. Without PyTorch and Transformers installed, 156 pass and 13 model-dependent tests are skipped. GitHub Actions runs a syntax check and this lightweight suite.

## Project structure

```text
.
├── assets/                  # README images
├── text_summarization/
│   ├── app.py               # Entry point (web UI / evaluation)
│   ├── config.py            # Central configuration
│   ├── interface/           # Gradio UI and validation
│   ├── services/            # Workflow orchestration
│   ├── models/              # Model loading and inference
│   ├── utils/               # Preprocessing, metrics, logging
│   ├── tests/
│   └── docs/
└── LICENSE
```

## Language support

Summarization is intended for **English** text. The Arabic toggle translates parts of the interface and its messages; it does not add Arabic summarization.

## Author

**Gerges Emad**, AI Engineer · [GitHub](https://github.com/Gerges-ML)

Built the application layers around the pretrained model: preprocessing, inference service, Gradio interface, evaluation workflow and tests.

Released under the [MIT License](LICENSE).
