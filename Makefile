.PHONY: help install test cover lint fmt run graph demo clean

help:
	@grep -E '^[a-z-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-10s\033[0m %s\n", $$1, $$2}'

install: ## install with dev extras
	python -m pip install -e '.[dev]'

test: ## run the test suite
	python -m pytest

cover: ## run tests with a coverage report
	python -m pytest --cov=orchestrator --cov-report=term-missing

lint: ## check style and imports
	python -m ruff check orchestrator tests examples

fmt: ## autofix what ruff can
	python -m ruff check --fix orchestrator tests examples

run: ## run the example workflow (offline, no API key)
	python examples/research_workflow.py

demo: run ## alias for `run`

graph: ## print the example workflow as a Mermaid diagram
	python -m orchestrator.cli graph

clean:
	rm -rf .pytest_cache .ruff_cache .coverage htmlcov .checkpoints traces **/__pycache__
