.PHONY: setup data figures paper test lint format check-emdashes all clean

PYTHON ?= python3.11
VENV   ?= .venv
PIP    := $(VENV)/bin/pip
PY     := $(VENV)/bin/python
PYTEST := $(VENV)/bin/pytest

PAPER_DIR := paper
PAPER_TEX := hodge-goat.tex
PAPER_PDF := $(PAPER_DIR)/hodge-goat.pdf

setup:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

data:
	$(PY) -m src.scrape

figures:
	$(PY) -m src.viz

test:
	$(PYTEST)

lint:
	$(VENV)/bin/ruff check src tests
	$(VENV)/bin/black --check src tests

format:
	$(VENV)/bin/ruff check --fix src tests
	$(VENV)/bin/black src tests

check-emdashes:
	@if grep -nP '\x{2014}' $(PAPER_DIR)/$(PAPER_TEX); then \
		echo "ERROR: em dash (U+2014) found in $(PAPER_TEX). Replace with colon, semicolon, or period."; \
		exit 1; \
	fi
	@if grep -nP ' \x{2013} ' $(PAPER_DIR)/$(PAPER_TEX); then \
		echo "ERROR: spaced en dash (U+2013) used as em dash in $(PAPER_TEX). Replace."; \
		exit 1; \
	fi
	@echo "em-dash check passed."

paper: check-emdashes
	cd $(PAPER_DIR) && xelatex -interaction=nonstopmode $(PAPER_TEX)
	cd $(PAPER_DIR) && bibtex $(basename $(PAPER_TEX))
	cd $(PAPER_DIR) && xelatex -interaction=nonstopmode $(PAPER_TEX)
	cd $(PAPER_DIR) && xelatex -interaction=nonstopmode $(PAPER_TEX)

all: setup data figures test paper

clean:
	rm -rf $(VENV)
	rm -rf .pytest_cache .ruff_cache
	find . -name __pycache__ -type d -exec rm -rf {} +
	cd $(PAPER_DIR) && rm -f *.aux *.log *.out *.bbl *.blg *.toc *.fls *.fdb_latexmk *.synctex.gz *.xdv
