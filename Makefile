.DEFAULT_GOAL := help
.PHONY: help install up down db migrate dev test lint fmt demo eval eval-quick logs

help: ## List available targets
	@grep -E '^[a-z-]+:.*##' $(MAKEFILE_LIST) | awk -F':.*## ' '{printf "  \033[36m%-11s\033[0m %s\n", $$1, $$2}'

install: ## Create .venv with locked dependencies, including the local models extra
	uv sync --locked --extra local

up: ## Build and start DocVault, both databases and the RAG API in Docker
	docker compose up --build -d --wait rag

down: ## Stop containers (add -v manually to also drop the volumes)
	docker compose down

logs: ## Tail RAG API logs
	docker compose logs -f rag

db: ## Start only the pgvector Postgres (port 5433) for local development
	docker compose up -d --wait rag-db

migrate: ## Apply SQL migrations
	uv run docvault-rag migrate

dev: ## Run the API locally with auto-reload on :8090
	uv run uvicorn docvault_rag.api.app:app_factory --factory --reload --port 8090

test: ## Run the test suite (needs Postgres with pgvector; see README)
	uv run pytest

lint: ## Lint and check formatting
	uv run ruff check .
	uv run ruff format --check .

fmt: ## Auto-fix lint issues and format
	uv run ruff check --fix .
	uv run ruff format .

demo: ## End-to-end walkthrough against the Docker stack (curl + jq)
	./scripts/demo.sh

eval: ## Full retrieval benchmark on BEIR SciFact (downloads data and models once)
	uv run docvault-rag eval --dataset scifact --chunking structure,recursive,fixed,semantic

eval-quick: ## 50-query smoke run of the benchmark
	uv run docvault-rag eval --dataset scifact --max-queries 50 --out .data/results
