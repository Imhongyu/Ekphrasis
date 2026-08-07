PYTHON ?= python3
CACHE_DIR ?= /tmp/ekphrasis-cache

.PHONY: help setup check test figures paper

help:
	@echo "make setup    Create .venv and install Python dependencies"
	@echo "make check    Validate the release and compile-check Python sources"
	@echo "make test     Run release integrity tests"
	@echo "make figures  Regenerate the main figures and tables"
	@echo "make paper    Compile the paper PDF"

setup:
	$(PYTHON) -m venv .venv
	.venv/bin/python -m pip install --upgrade pip
	.venv/bin/python -m pip install -r requirements.txt

check:
	$(PYTHON) scripts/validate_final_release.py
	$(PYTHON) -m unittest discover -s tests -v
	$(PYTHON) -m compileall -q src prompts scripts

test:
	$(PYTHON) -m unittest discover -s tests -v

figures:
	mkdir -p "$(CACHE_DIR)/fontconfig" "$(CACHE_DIR)/matplotlib"
	XDG_CACHE_HOME="$(CACHE_DIR)" MPLCONFIGDIR="$(CACHE_DIR)/matplotlib" $(PYTHON) scripts/plot_data_driven_figures_and_tables.py

paper:
	cd paper && latexmk -pdf -interaction=nonstopmode -halt-on-error main.tex
