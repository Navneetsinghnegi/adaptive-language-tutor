# ─────────────────────────────────────────────────────────────────────────────
#  Voice Language Tutor — Makefile
#
#  Usage:
#    make setup        First-time dev environment setup
#    make dev          Start the full stack with hot reload
#    make test         Run the full test suite
#    make lint         Run linter and type checker
#    make build        Build production Docker images
#    make clean        Remove all containers, volumes, caches
# ─────────────────────────────────────────────────────────────────────────────

.PHONY: help setup dev prod test test-watch lint format build clean \
        db-migrate db-upgrade db-downgrade logs shell-backend

# Default target
help:
	@echo ""
	@echo "  Voice Language Tutor"
	@echo ""
	@echo "  make setup          First-time setup (venv, npm install, .env)"
	@echo "  make dev            Start stack with hot reload (Docker)"
	@echo "  make dev-local      Start backend+frontend locally (no Docker)"
	@echo "  make prod           Start production stack"
	@echo "  make test           Run full test suite"
	@echo "  make test-watch     Run tests in watch mode"
	@echo "  make lint           Ruff + mypy"
	@echo "  make format         Auto-format with ruff"
	@echo "  make build          Build all Docker images"
	@echo "  make clean          Remove containers, volumes, caches"
	@echo "  make db-migrate m=  Generate migration: make db-migrate m='add col'"
	@echo "  make db-upgrade     Apply all pending migrations"
	@echo "  make logs           Tail all container logs"
	@echo ""


# ── Setup ─────────────────────────────────────────────────────────────────────

setup:
	@echo "→ Copying .env.example → .env (edit this file with your API keys)"
	@cp -n .env.example .env || true
	@echo "→ Creating Python virtual environment"
	@cd backend && python3 -m venv .venv
	@echo "→ Installing Python dependencies"
	@cd backend && .venv/bin/pip install -q --upgrade pip && .venv/bin/pip install -r requirements.txt
	@echo "→ Installing Node dependencies"
	@cd frontend && npm install
	@echo ""
	@echo "✓ Setup complete. Edit .env with your API keys, then run: make dev"


# ── Development ───────────────────────────────────────────────────────────────

dev:
	@echo "→ Starting dev stack (hot reload enabled)"
	docker compose -f docker-compose.yml -f docker-compose.dev.yml up --build

dev-local:
	@echo "→ Starting backend (uvicorn --reload) and frontend (vite) locally"
	@trap 'kill 0' SIGINT; \
	  cd backend && .venv/bin/uvicorn main:app --reload --port 8000 & \
	  cd frontend && npm run dev & \
	  wait


# ── Production ────────────────────────────────────────────────────────────────

prod:
	docker compose up --build -d
	@echo "✓ Stack running at http://localhost:3000"


# ── Testing ───────────────────────────────────────────────────────────────────

test:
	@echo "→ Running backend tests"
	@cd backend && .venv/bin/pytest tests/ \
	    -v \
	    --tb=short \
	    --cov=. \
	    --cov-report=term-missing \
	    --cov-omit="tests/*,migrations/*" \
	    -q

test-watch:
	@cd backend && .venv/bin/ptw tests/ -- -v --tb=short

test-ci:
	@cd backend && \
	  ANTHROPIC_API_KEY=sk-ant-test \
	  OPENAI_API_KEY=sk-test \
	  ELEVENLABS_API_KEY=test \
	  DATABASE_URL="sqlite+aiosqlite:///:memory:" \
	  ENVIRONMENT=testing \
	  .venv/bin/pytest tests/ -v --tb=short -x


# ── Code quality ──────────────────────────────────────────────────────────────

lint:
	@echo "→ Ruff check"
	@cd backend && .venv/bin/ruff check . --output-format=text
	@echo "→ mypy"
	@cd backend && .venv/bin/mypy . --ignore-missing-imports --no-strict-optional || true

format:
	@cd backend && .venv/bin/ruff format .
	@cd backend && .venv/bin/ruff check . --fix
	@echo "✓ Formatted"


# ── Docker ────────────────────────────────────────────────────────────────────

build:
	docker compose build

build-backend:
	docker build -f docker/Dockerfile.backend -t vlt-backend:latest .

build-frontend:
	docker build -f docker/Dockerfile.frontend \
	  --build-arg VITE_API_URL=http://localhost:8000 \
	  --build-arg VITE_WS_URL=ws://localhost:8000 \
	  -t vlt-frontend:latest .


# ── Database ──────────────────────────────────────────────────────────────────

db-migrate:
	@if [ -z "$(m)" ]; then echo "Usage: make db-migrate m='description'"; exit 1; fi
	@cd backend && .venv/bin/alembic revision --autogenerate -m "$(m)"

db-upgrade:
	@cd backend && .venv/bin/alembic upgrade head

db-downgrade:
	@cd backend && .venv/bin/alembic downgrade -1

db-history:
	@cd backend && .venv/bin/alembic history --verbose


# ── Utility ───────────────────────────────────────────────────────────────────

logs:
	docker compose logs -f --tail=100

logs-backend:
	docker compose logs -f backend --tail=100

shell-backend:
	docker compose exec backend bash

shell-redis:
	docker compose exec redis redis-cli

clean:
	@echo "→ Stopping and removing containers, volumes"
	docker compose down -v --remove-orphans
	@echo "→ Removing Python caches"
	find backend -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find backend -name "*.pyc" -delete 2>/dev/null || true
	rm -rf backend/.pytest_cache backend/.coverage backend/htmlcov
	@echo "→ Removing frontend build"
	rm -rf frontend/dist frontend/node_modules
	@echo "✓ Clean"

# Seed the DB with sample data for manual testing
seed:
	@cd backend && .venv/bin/python scripts/seed_dev_data.py

# Show current stack status
status:
	docker compose ps
	@echo ""
	@echo "Backend health:"
	@curl -sf http://localhost:8000/health 2>/dev/null || echo "  (not running)"
