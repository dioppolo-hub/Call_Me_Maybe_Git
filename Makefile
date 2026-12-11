PYTHON := python3
CACHE_ROOT := $(CURDIR)/.cache

export UV_PROJECT_ENVIRONMENT := $(CURDIR)/.venv
export UV_CACHE_DIR := $(CACHE_ROOT)/uv
export HF_HOME := $(CACHE_ROOT)/huggingface
export XDG_CACHE_HOME := $(CACHE_ROOT)
export TMPDIR := $(CACHE_ROOT)/tmp
FUNC_DEF ?= data/input/functions_definition.json
INPUT ?= data/input/function_calling_tests.json
OUTPUT ?= data/output/function_calling_results.json

install:
	mkdir -p "$(UV_CACHE_DIR)" "$(HF_HOME)" "$(TMPDIR)"
	uv sync

run:
	time uv run --no-sync python -m src \
		--functions_definition $(FUNC_DEF) \
		--input $(INPUT) \
		--output $(OUTPUT)

debug:
	uv run --no-sync python -m pdb -m src \
		--functions_definition $(FUNC_DEF) \
		--input $(INPUT) \
		--output $(OUTPUT)

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	rm -rf .pytest_cache .mypy_cache

lint: mypy flake8

lint-strict: lint
	mypy . --strict

flake8:
	flake8 src --extend-exclude=.venv,src/llm_sdk

mypy:
	mypy . --warn-return-any \
	--warn-unused-ignores \
	--ignore-missing-imports \
	--disallow-untyped-defs \
	--exclude 'src/llm_sdk/*' \
	--check-untyped-defs

.PHONY: lint mypy flake8 run clean install debug lint-strict