PYTHON ?= python
BACKEND_DIR := backend
VENV_PYTHON := $(BACKEND_DIR)/venv/bin/python
FRONTEND_DIR := frontend
ENV_FILE ?= $(BACKEND_DIR)/.env
TEST_ENV := SKIP_OPENAI_CONNECTIVITY_CHECK=true ALLOW_AGENT_FALLBACKS=true ALLOW_ROUTER_FALLBACK=true

ifneq ("$(wildcard $(ENV_FILE))","")
	include $(ENV_FILE)
	export $(shell sed -ne 's/^\([A-Za-z_][A-Za-z0-9_]*\)=.*/\1/p' $(ENV_FILE))
endif

.DEFAULT_GOAL := help

.PHONY: help install install-dev install-frontend run run-frontend run-dev run-full demo interactive test coverage lint fmt format typecheck clean clean-all docker-up docker-down docker-logs docker-logs-frontend frontend-build migrate revision alembic-head

help: ## Show available make targets
	@grep -hE '^[a-zA-Z_-]+:.*##' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*##"} {printf "%-24s %s\n", $$1, $$2}'

install: ## Install backend dependencies needed for testing
	cd $(BACKEND_DIR) && $(PYTHON) -m pip install -e '.[test]'

install-dev: ## Install backend dependencies with dev tooling
	cd $(BACKEND_DIR) && $(PYTHON) -m pip install -e '.[dev,test]'

install-frontend: ## Install frontend dependencies
	cd $(FRONTEND_DIR) && npm install

run: ## Start the FastAPI backend with auto-reload
	cd $(BACKEND_DIR) && uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

run-frontend: ## Start the frontend development server
	cd $(FRONTEND_DIR) && npm run dev

run-dev: ## Start both backend and frontend in development mode (requires 2 terminals)
	@echo "Starting backend and frontend in development mode..."
	@echo "Run these commands in separate terminals:"
	@echo "  Terminal 1: make run"
	@echo "  Terminal 2: make run-frontend"
	@echo "Or use: make run-full (starts both with Docker)"

run-full: docker-up ## Start full stack with Docker (backend + frontend + database)

demo: ## Run the console demo with safe fallbacks
	cd $(BACKEND_DIR) && $(TEST_ENV) $(PYTHON) -m src.main

interactive: ## Launch interactive console mode with safe fallbacks
	cd $(BACKEND_DIR) && $(TEST_ENV) $(PYTHON) -m src.main interactive

test: ## Run the full test suite
	cd $(BACKEND_DIR) && $(TEST_ENV) ./venv/bin/python -m pytest

coverage: ## Run tests with coverage reports (HTML output in backend/htmlcov)
	cd $(BACKEND_DIR) && $(TEST_ENV) ./venv/bin/python -m pytest --cov-report=term-missing --cov-report=html

lint: ## Run Ruff lint checks
	cd $(BACKEND_DIR) && $(PYTHON) -m ruff check src tests

format: ## Format code with Black and organize imports with Ruff
	cd $(BACKEND_DIR) && $(PYTHON) -m ruff check src tests --fix-only --exit-zero
	cd $(BACKEND_DIR) && $(PYTHON) -m black src tests

fmt: format ## Alias for the format target

typecheck: ## Run mypy static type checks
	cd $(BACKEND_DIR) && $(PYTHON) -m mypy src

frontend-build: ## Build frontend for production
	cd $(FRONTEND_DIR) && npm run build

clean: ## Remove Python caches and coverage artifacts
	find $(BACKEND_DIR) -type d -name '__pycache__' -prune -exec rm -rf {} +
	rm -rf $(BACKEND_DIR)/.pytest_cache $(BACKEND_DIR)/.mypy_cache $(BACKEND_DIR)/htmlcov $(BACKEND_DIR)/.coverage
	rm -rf $(FRONTEND_DIR)/dist $(FRONTEND_DIR)/node_modules/.cache

clean-all: clean ## Clean and stop Docker services
	docker compose down --remove-orphans || true
	rm -rf $(FRONTEND_DIR)/node_modules

docker-up: ## Start the full Docker stack
	docker compose up -d --build

docker-down: ## Stop the Docker stack
	docker compose down

docker-logs: ## Tail backend logs from Docker
	docker compose logs -f backend

docker-logs-frontend: ## Tail frontend logs from Docker
	docker compose logs -f frontend

migrate: ## Apply database migrations (alembic upgrade head)
	cd $(BACKEND_DIR) && alembic upgrade head

revision: ## Create a new Alembic revision (MESSAGE="description")
ifndef MESSAGE
	$(error MESSAGE is required. Usage: make revision MESSAGE="Add new table")
endif
	cd $(BACKEND_DIR) && alembic revision --autogenerate -m "$(MESSAGE)"

alembic-head: migrate ## Alias for applying the latest migration

# Development workflow shortcuts
setup: install-dev install-frontend ## Install all dependencies (backend + frontend)

dev-setup: setup ## Complete development setup
	@echo "Development setup complete!"
	@echo "Available commands:"
	@echo "  make run          - Start backend only"
	@echo "  make run-frontend - Start frontend only"
	@echo "  make run-full     - Start full stack with Docker"
	@echo "  make test         - Run backend tests"
	@echo "  Frontend: http://localhost:3000"
	@echo "  Backend:  http://localhost:8000"

test-frontend: ## Test frontend build
	cd $(FRONTEND_DIR) && npm run build

test-all: test test-frontend ## Run all tests (backend + frontend build test)
