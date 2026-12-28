.DEFAULT_GOAL := help
PY := uv run

DEMO_ARGS ?=
D2 ?= $(shell command -v d2 2>/dev/null || echo docker run --rm -v "$(CURDIR):/work" -w /work terrastruct/d2)

.PHONY: help install lint format type test test-ci test-integration eval eval-challenge eval-supply-chain baseline-bm25 judge-calibration judge-calibration-dry benchmark live live-dry list-presets demo demo-export live-summary eval-embeddings eval-challenge-embeddings eval-supply-chain-embeddings record-eval-synthesis record-challenge-synthesis record-supply-chain-synthesis architecture up down logs migrate reset-db revision project reproject train-decision mcp api clean

help: ## Show this help
	@grep -E '^[a-zA-Z0-9_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## Sync dependencies
	uv sync

lint: ## Run ruff
	$(PY) ruff check src tests scripts evals migrations

format: ## Auto-format with ruff
	$(PY) ruff check --fix src tests scripts evals migrations
	$(PY) ruff format src tests scripts evals migrations

type: ## Run mypy
	$(PY) mypy src evals scripts

test: ## Run unit tests (no services required)
	$(PY) pytest -m "not integration"

test-ci: lint type test ## Full offline CI gate

test-integration: ## Run integration tests (requires docker-compose up)
	$(PY) pytest -m "integration and not benchmark and not eval and not challenge_eval and not supply_chain_eval"

eval: ## Run the deterministic offline evaluation gate (requires services)
	EVAL_SUITE=acme $(PY) pytest -m eval

eval-challenge: ## Run the deterministic Vault challenge gate (requires services)
	EVAL_SUITE=vault $(PY) pytest -m challenge_eval

eval-supply-chain: ## Run the deterministic supply-chain version/KEV gate (requires services)
	EVAL_SUITE=supply_chain $(PY) pytest -m supply_chain_eval

baseline-bm25: ## Run the offline BM25 retrieval-only baseline (no services or API keys)
	$(PY) python -m scripts.run_bm25_baseline

judge-calibration: ## Run the 60-answer cross-provider judge calibration (free keys, cap 75 calls, not a CI gate)
	$(PY) python -m scripts.run_judge_calibration $(JUDGE_ARGS)

judge-calibration-dry: ## Show planned judge calls and cache hits without network access
	$(PY) python -m scripts.run_judge_calibration --dry-run

benchmark: ## Run the live OpenRouter benchmark (requires services and API key)
	EVAL_SUITE=acme $(PY) pytest -m benchmark

list-presets: ## Show free-tier live benchmark provider presets
	$(PY) python -m scripts.run_live_benchmark --list-presets

live: ## Resumable live benchmark (SUITE=supply_chain PROVIDER=gemini MODEL=<current-free-model-id>)
	EVAL_SUITE=$(or $(SUITE),supply_chain) $(PY) python -m scripts.run_live_benchmark \
		--suite $(or $(SUITE),supply_chain) \
		--provider $(or $(PROVIDER),gemini) --model "$(MODEL)" \
		--max-calls $(or $(MAX_CALLS),60) --delay $(or $(DELAY),4) $(LIVE_ARGS)

demo: ## Offline walkthrough of curated supply-chain cases (DEMO_ARGS="--live" reads cache)
	$(PY) python -m scripts.demo_supply_chain $(DEMO_ARGS)

demo-export: ## Export curated site traces (SOURCE=recorded|live PROVIDER= MODEL=)
	$(PY) python -m scripts.export_demo_traces --source $(or $(SOURCE),recorded) $(if $(PROVIDER),--provider "$(PROVIDER)") $(if $(MODEL),--model "$(MODEL)")

live-summary: ## Print markdown tables from finalized live benchmark reports
	$(PY) python -m scripts.summarize_live

live-dry: ## Show planned live calls and cache hits/misses (SUITE= PROVIDER= MODEL=)
	EVAL_SUITE=$(or $(SUITE),supply_chain) $(PY) python -m scripts.run_live_benchmark --dry-run \
		--suite $(or $(SUITE),supply_chain) \
		--provider $(or $(PROVIDER),gemini) --model "$(MODEL)" $(LIVE_ARGS)

eval-embeddings: ## Rebuild the committed Acme OpenRouter embedding cache
	EVAL_SUITE=acme $(PY) python -m scripts.build_eval_embeddings

eval-challenge-embeddings: ## Rebuild the committed Vault challenge embedding cache
	EVAL_SUITE=vault $(PY) python -m scripts.build_eval_embeddings --suite vault

eval-supply-chain-embeddings: ## Rebuild the committed supply-chain embedding cache
	EVAL_SUITE=supply_chain $(PY) python -m scripts.build_eval_embeddings --suite supply_chain

record-eval-synthesis: ## Re-record deterministic Acme synthesis fixtures from OpenRouter
	EVAL_SUITE=acme $(PY) python -m scripts.record_eval_synthesis

record-challenge-synthesis: ## Re-record deterministic Vault synthesis fixtures from OpenRouter
	EVAL_SUITE=vault $(PY) python -m scripts.record_eval_synthesis

record-supply-chain-synthesis: ## Re-record deterministic supply-chain synthesis fixtures from OpenRouter
	EVAL_SUITE=supply_chain $(PY) python -m scripts.record_eval_synthesis

architecture: ## Re-render D2 architecture diagrams as SVG
	$(D2) --layout tala docs/architecture-query.d2 docs/architecture-query.svg
	$(D2) --layout tala docs/architecture-ingestion.d2 docs/architecture-ingestion.svg

up: ## Start local infrastructure
	docker compose up -d

down: ## Stop local infrastructure
	docker compose down -v

logs: ## Tail infrastructure logs
	docker compose logs -f

migrate: ## Apply database migrations
	$(PY) alembic upgrade head

reset-db: ## Rebuild the schema from scratch (destroys local data)
	$(PY) alembic downgrade base
	$(PY) alembic upgrade head

revision: ## Create a new autogenerated migration message="..."
	$(PY) alembic revision --autogenerate -m "$(message)"

project: ## Run the outbox projector once
	$(PY) python -m src.ingestion.projector

reproject: ## Re-enqueue edge UPSERTs to backfill evidence_chunk_id
	$(PY) python -m scripts.reproject_edges

train-decision: ## Train the local decision policy model
	$(PY) python scripts/train_decision_policy.py

mcp: ## Run the MCP server over stdio
	$(PY) python -m src.mcp_server.server

api: ## Run the FastAPI app with uvicorn
	$(PY) uvicorn src.api.main:app --reload --host 0.0.0.0 --port 8000

clean: ## Remove caches
	rm -rf .pytest_cache .mypy_cache .ruff_cache **/__pycache__
