.PHONY: install format lint test test-all test-notebooks clean redis-start redis-stop check-types docs-build docs-serve check help
.DEFAULT_GOAL := help

# Allow passing arguments to make targets (e.g., make test ARGS="--run-api-tests")
ARGS ?=

# pytest-xdist workers for the test targets. `auto` counts physical cores. CI
# sets 4: its runners have 4 vCPUs on 2 physical cores.
XDIST_WORKERS ?= auto
PYTEST_XDIST = -n $(XDIST_WORKERS) --dist worksteal

install: ## Install the project and all dependencies
	@echo "🚀 Installing project dependencies with uv"
	uv sync --all-extras

redis-start: ## Start Redis in Docker
	@echo "🐳 Starting Redis"
	docker run -d --name redis -p 6379:6379 redis:8.4
	@sleep 1
	@docker exec redis redis-cli INFO server | grep redis_version

redis-stop: ## Stop Redis Docker container
	@echo "🛑 Stopping Redis"
	docker stop redis || true
	docker rm redis || true

format: ## Format code with isort and black
	@echo "🎨 Formatting code"
	uv run isort ./redisvl ./tests/ --profile black
	uv run black --target-version py311 ./redisvl ./tests/

check-format: ## Check code formatting
	@echo "🔍 Checking code formatting"
	uv run black --target-version py311 --check ./redisvl ./tests/

sort-imports: ## Sort imports with isort
	@echo "📦 Sorting imports"
	uv run isort ./redisvl ./tests/ --profile black

check-sort-imports: ## Check import sorting
	@echo "🔍 Checking import sorting"
	uv run isort ./redisvl ./tests/ --check-only --profile black

check-lint: ## Run pylint
	@echo "🔍 Running pylint"
	uv run pylint --rcfile=.pylintrc ./redisvl

check-types: ## Run mypy type checking
	@echo "🔍 Running mypy type checking"
	uv run python -m mypy ./redisvl

lint: format check-types ## Run all linting (format + type check)
	
test: ## Run tests (pass extra args with ARGS="...")
	@echo "🧪 Running tests"
	uv run python -m pytest $(PYTEST_XDIST) --log-level=CRITICAL $(ARGS)
	
test-verbose: ## Run tests with verbose output
	@echo "🧪 Running tests (verbose)"
	uv run python -m pytest $(PYTEST_XDIST) -vv -s --log-level=CRITICAL $(ARGS)
	
test-all: ## Run all tests including API tests
	@echo "🧪 Running all tests including API tests"
	uv run python -m pytest $(PYTEST_XDIST) --log-level=CRITICAL --run-api-tests $(ARGS)

# nbval defaults to a 2000s per-cell timeout, so a cell that blocks on a network
# call can silently add half an hour to CI. Cap it: no legitimate cell is slow.
NBVAL_CELL_TIMEOUT ?= 60

# Every cell in this notebook is NBVAL_SKIP -- it needs a hosted LangCache cache
# ID and API key -- so collecting it only starts a kernel to validate nothing.
# Drop the ignore if any of its cells ever become runnable in CI.
NBVAL_IGNORE = --ignore=./docs/user_guide/13_langcache_semantic_cache.ipynb

test-notebooks: ## Run notebook tests
	@echo "📓 Running notebook tests"
	@echo "🔍 Checking Redis version..."
	@if uv run python -c "import redis; from redisvl.redis.connection import supports_svs; client = redis.Redis.from_url('redis://localhost:6379'); exit(0 if supports_svs(client) else 1)" 2>/dev/null; then \
		echo "✅ Redis 8.2.0+ detected - running all notebooks"; \
		uv run python -m pytest --nbval-lax --nbval-cell-timeout=$(NBVAL_CELL_TIMEOUT) ./docs/user_guide -vvv $(NBVAL_IGNORE) $(ARGS); \
	else \
		echo "⚠️ Redis < 8.2.0 detected - skipping SVS notebook"; \
		uv run python -m pytest --nbval-lax --nbval-cell-timeout=$(NBVAL_CELL_TIMEOUT) ./docs/user_guide -vvv $(NBVAL_IGNORE) --ignore=./docs/user_guide/09_svs_vamana.ipynb $(ARGS); \
	fi

check: lint test ## Run all checks (lint + test)

docs-build: ## Build documentation
	@echo "📚 Building documentation"
	uv run make -C docs html

docs-serve: ## Serve documentation locally
	@echo "🌐 Serving documentation at http://localhost:8000"
	@echo "📁 Make sure docs are built first with 'make docs-build'"
	uv run python -m http.server --directory docs/_build/html

build: ## Build wheel and source distribution
	@echo "🏗️ Building distribution packages"
	uv build

clean: ## Clean up build artifacts and caches
	@echo "🧹 Cleaning up directory"
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type d -name ".pytest_cache" -exec rm -rf {} +
	find . -type d -name ".mypy_cache" -exec rm -rf {} +
	find . -type d -name ".coverage" -delete
	find . -type d -name "htmlcov" -exec rm -rf {} +
	find . -type d -name "dist" -exec rm -rf {} +
	find . -type d -name "build" -exec rm -rf {} +
	find . -type d -name "*.egg-info" -exec rm -rf {} +
	find . -type d -name "_build" -exec rm -rf {} +
	find . -type f -name "*.log" -exec rm -rf {} +

help: ## Show this help message
	@echo "Available commands:"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | sort | awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'
