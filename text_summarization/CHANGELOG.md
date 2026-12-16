# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

---

## [1.0.0] — 2025

### Added
- Abstractive summarization pipeline using `t5-small` (60.5 M parameters)
- Gradio interface with a limited English/Arabic presentation toggle; summarization remains English-focused
- ROUGE-1, ROUGE-2, and ROUGE-L overlap indicators (source comparison in the UI, reference highlights in batch evaluation)
- Animated visual metric progress bars rendered inline
- Adjustable generation parameters: beam width, max tokens, length penalty, no-repeat n-gram
- Three built-in example articles (Climate, AI, Health)
- Batch ROUGE evaluation across CNN/DailyMail test samples with tabular report
- GPU auto-detection (CUDA / CPU fallback)
- `InputValidator` class — pure validation logic, independently testable without Gradio
- `ValidationResult` dataclass — typed, immutable validation outcome
- `SummarizationService` orchestration layer decoupled from model internals
- `Summarizer` class — single responsibility for `model.generate()` calls
- Lazy-cached model and tokenizer loading via `models/model_loader.py`
- Centralised configuration via `config.py` (all constants, zero magic numbers)
- Project-wide structured logging factory (`utils/logger.py`) with optional file rotation
- Full text preprocessing pipeline: URL removal, whitespace normalisation, lowercasing
- Pytest coverage for preprocessing, model loading, service orchestration, validation, and UI rendering
- `conftest.py` for automatic `sys.path` setup in pytest
- MIT License

---

## [Unreleased]

### Changed
- Redesigned the README with a banner, interface screenshot and engineering decisions
- Moved LICENSE to the repository root
- Limited Gradio to versions below 6
- Corrected the Arabic interface wording from extractive to abstractive summarization
- Replaced notebook-oriented documentation with verified local setup, architecture, and model-scope guides
- Rewrote the repository README and removed its duplicate copy from `text_summarization/`
- Added a lightweight GitHub Actions syntax and unit-test workflow

### Fixed
- Validate minimum article length after preprocessing removes URLs and other characters
- Validate batch sample counts and dataset sample indices against valid ranges
- Escape dynamic text in generated HTML output
- Defer Gradio and model imports so lightweight unit tests do not require inference dependencies

### Planned
- Fine-tuning T5-small on CNN/DailyMail for improved ROUGE scores
- Upgrade path to T5-base / T5-large
- Arabic text summarization via AraT5 / AraBERT
- PDF and plain-text file upload support in the Gradio interface
- HuggingFace Spaces / Docker deployment
- Multilingual extension via mT5 or mBART
