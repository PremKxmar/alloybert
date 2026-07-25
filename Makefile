# AlloyBERT — common workflows.
# `make help` lists every target.

PYTHON      ?= python3
PIP         ?= $(PYTHON) -m pip
CONFIG      ?= configs/finetune_ys_cls.yaml
CHECKPOINT  ?= outputs/ys_cls/best_model.pt
DATA_DIR    ?= data/processed/ys_binary
REPORT_DIR  ?= reports

.DEFAULT_GOAL := help
.PHONY: help install install-dev install-full test test-cov lint format audit train evaluate benchmark explain reproduce clean

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Install the package (metrics, data tooling, CLI)
	$(PIP) install -e .

install-dev: ## Install with the test and lint toolchain
	$(PIP) install -e ".[baselines,dev]"

install-full: ## Install everything, including torch and transformers
	$(PIP) install -e ".[all]"

test: ## Run the test suite
	$(PYTHON) -m pytest

test-cov: ## Run the test suite with a coverage report
	$(PYTHON) -m pytest --cov=alloybert --cov-report=term-missing

lint: ## Check style
	$(PYTHON) -m ruff check src tests scripts
	$(PYTHON) -m ruff format --check src tests scripts

format: ## Apply formatting and safe lint fixes
	$(PYTHON) -m ruff format src tests scripts
	$(PYTHON) -m ruff check --fix src tests scripts

audit: ## Report duplication, leakage and label noise in the splits
	$(PYTHON) scripts/audit_splits.py --data-dir $(DATA_DIR)

train: ## Fine-tune AlloyBERT (CONFIG=... to override)
	$(PYTHON) -m alloybert train --config $(CONFIG)

evaluate: ## Score a checkpoint on the held-out split
	$(PYTHON) -m alloybert evaluate --config configs/eval.yaml \
		--checkpoint $(CHECKPOINT) --report-dir $(REPORT_DIR)

benchmark: ## Run the shallow baselines head to head
	$(PYTHON) -m alloybert benchmark --report-dir $(REPORT_DIR) \
		--include-transformer $(REPORT_DIR)/alloybert_predictions.csv

explain: ## Attribute one prediction to its input tokens
	$(PYTHON) -m alloybert explain --checkpoint $(CHECKPOINT)

reproduce: train evaluate benchmark ## Full pipeline: train, evaluate, benchmark

clean: ## Remove caches and build artefacts
	rm -rf .pytest_cache .ruff_cache .coverage coverage.xml htmlcov build dist *.egg-info
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
