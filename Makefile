.PHONY: install lint lint-fix unit-test unit-tests-ci clean help

help:
	@echo "Available targets:"
	@echo "  install - Install dependencies from pyproject.toml"
	@echo "  lint    - Run ruff linter"
	@echo "  lint-fix - Run ruff linter and fix issues"
	@echo "  unit-tests    - Run unit tests"
	@echo "  unit-tests-ci - Run unit tests and generate coverage report"
	@echo "  clean    - Remove cache and build artifacts"

install:
	@poetry install
	@poetry run pre-commit install

lint:
	@poetry run ruff check
	@poetry run ruff format --check

lint-fix:
	@poetry run ruff check --fix
	@poetry run ruff format

unit-tests:
#  later add --cov-fail-under=90
	@poetry run pytest

unit-tests-ci:
	@poetry run pytest --cov-report=xml:coverage.xml

clean:
	@rm -rf .pytest_cache .ruff_cache .coverage coverage.xml build dist
	@find . -name __pycache__ | xargs rm -rf

.DEFAULT_GOAL := help
