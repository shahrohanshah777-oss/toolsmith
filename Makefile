# Every target is a single command, so it can also be run directly on Windows without make
# (see README "Running it"). PY defaults to the local venv; CI overrides it with PY=python.
ifeq ($(OS),Windows_NT)
PY ?= .venv/Scripts/python.exe
else
PY ?= .venv/bin/python
endif

.PHONY: install install-ml lock lint format typecheck test smoke check probe-templates probe-summary annotate bench-progress bench-hash bench-check dev-sets drafts-check review finalize

install:            ## core + dev tools, editable
	uv pip install -p $(PY) -r requirements-dev.txt && uv pip install -p $(PY) --no-deps -e .

install-ml:         ## CPU ML stack for smoke mode (torch CPU, transformers, trl, peft, datasets)
	uv pip install -p $(PY) --torch-backend cpu -r requirements-ml-cpu.txt

lock:               ## regenerate exact pins from pyproject.toml and requirements-ml-cpu.in
	uv pip compile pyproject.toml --universal -p 3.12 --custom-compile-command "make lock" -o requirements.txt -q
	uv pip compile pyproject.toml --extra dev --extra hf --extra app -c requirements-ml-cpu.in --universal -p 3.12 --custom-compile-command "make lock" -o requirements-dev.txt -q
	uv pip compile requirements-ml-cpu.in --universal -p 3.12 --torch-backend cpu --emit-index-url --custom-compile-command "make lock" -o requirements-ml-cpu.txt -q

lint:
	$(PY) -m ruff check .
	$(PY) -m ruff format --check .

format:
	$(PY) -m ruff format .
	$(PY) -m ruff check --fix .

typecheck:
	$(PY) -m mypy

test:               ## unit tests (no ML stack needed)
	$(PY) -m pytest -m "not smoke"

smoke:              ## end-to-end CPU smoke runs (needs `make install-ml`; skips without it)
	$(PY) -m pytest -m smoke

check: lint typecheck test

probe-templates:    ## render candidate chat templates + token counts into results/phase0/
	$(PY) -m toolsmith.probe.chat_templates --out results/phase0/chat_templates

probe-summary:      ## tables from the T4 probe JSON in results/phase0/t4_probe/
	$(PY) -m toolsmith.probe.summarize --dir results/phase0/t4_probe

annotate:           ## annotation tool for writing Planner-Bench test cases (Gradio)
	$(PY) -m toolsmith.data.annotate

bench-progress:     ## test cases written per behavior vs targets
	$(PY) -m toolsmith.data.bench progress

bench-hash:         ## freeze the test sets (writes results/test_set_hash.txt)
	$(PY) -m toolsmith.data.bench hash

bench-check:        ## verify the frozen test-set hashes
	$(PY) -m toolsmith.data.bench check

dev-sets:           ## regenerate the templated dev sets (deterministic)
	$(PY) -m toolsmith.data.generate --track A --n 200 --out data/dev/track_a_dev.jsonl
	$(PY) -m toolsmith.data.generate --track B --n 40 --out data/dev/track_b_dev.jsonl

drafts-check:       ## build and validate the drafted test cases
	$(PY) -m toolsmith.data.drafts check

review:             ## review UI for the drafted test cases (Rohan)
	$(PY) -m toolsmith.data.drafts review

finalize:           ## write approved drafts to the test-set files
	$(PY) -m toolsmith.data.drafts finalize
