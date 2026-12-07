RUN := uv run --no-sync
PRM := $(RUN) python -m discourse_prm

CONFIG ?= experiment.toml
DATA_DIR ?= data/prepared
OUTPUT_DIR ?= outputs/experiment

.PHONY: help install test lint format typecheck check demo prepare train evaluate results

help:
	@printf '%s\n' \
		'make install    Install dependencies from uv.lock' \
		'make check      Run lint, type checks, and tests' \
		'make test       Run tests' \
		'make lint       Check lint and formatting' \
		'make typecheck  Check Python types' \
		'make format     Format Python code' \
		'make demo       Run the offline CPU demo' \
		'make prepare    Prepare data in DATA_DIR' \
		'make train      Train with CONFIG' \
		'make evaluate   Evaluate with CONFIG' \
		'make results    Show metrics from OUTPUT_DIR'

install:
	uv sync --locked

test:
	$(RUN) python -m pytest

lint:
	$(RUN) ruff check src tests
	$(RUN) ruff format --check src tests

format:
	$(RUN) ruff format src tests

typecheck:
	$(RUN) mypy src tests

check: lint typecheck test

demo:
	$(PRM) demo $(ARGS)

prepare:
	$(PRM) prepare --config "$(CONFIG)" "$(DATA_DIR)" $(ARGS)

train:
	$(PRM) train --config "$(CONFIG)" $(ARGS)

evaluate:
	$(PRM) evaluate --config "$(CONFIG)" $(ARGS)

results:
	$(PRM) results "$(OUTPUT_DIR)" $(ARGS)
