.PHONY: setup lint format test bench sweep train serve docker-build docker-run clean

UV ?= uv
PORT ?= 8771
BUNDLE := artifacts/models/manifest.json

setup:
	$(UV) sync --all-extras --dev
	$(UV) run lumen fetch-weights || echo "continuing: the random-init fallback backbone will be used"

lint:
	$(UV) run ruff check .
	$(UV) run ruff format --check .

format:
	$(UV) run ruff format .
	$(UV) run ruff check --fix .

test:
	$(UV) run pytest -q

bench:
	$(UV) run python -m lumen.bench

sweep:
	$(UV) run python -m lumen.bench.sweep

$(BUNDLE):
	$(UV) run lumen train

train: $(BUNDLE)

serve: $(BUNDLE)
	$(UV) run lumen serve --host 127.0.0.1 --port $(PORT)

docker-build:
	docker build -t lumen:local .

docker-run: $(BUNDLE)
	docker run --rm -p $(PORT):8771 -v "$(CURDIR)/artifacts/models:/app/artifacts/models:ro" -e APP_API_KEY lumen:local

clean:
	rm -rf .pytest_cache .ruff_cache .hypothesis benchmarks/quick
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
