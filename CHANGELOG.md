# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Added
- `eval.py` now takes command-line flags (`--dataset`, `--data-path`, `--bert-path`, `--llama-path`, `--device`, …) instead of hard-coded paths.
- `--output metrics.json` writes the evaluation results as JSON.
- `metrics.py`, a torch-free module for parsing answers and scoring them, with unit tests.
- GitHub Actions CI (ruff and pytest on Python 3.10 and 3.12) and Dependabot for workflow updates.

### Fixed
- A capitalised model answer such as `Anomalous` was counted as normal.
