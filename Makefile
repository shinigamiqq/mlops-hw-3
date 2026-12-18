.PHONY: up down clean health seed test eval load index check-data

up:
	@test -f .env || cp .env.example .env
	docker compose up -d --build

down:
	docker compose down

clean:
	@echo "WARNING: removes only this Compose project's persistent volumes (PostgreSQL and Qdrant)."
	docker compose down -v --remove-orphans

health:
	docker compose ps
	curl --fail http://localhost:8000/health
	curl --fail http://localhost:8001/health
	curl --fail http://localhost:6333/readyz

seed:
	docker compose exec app python scripts/seed.py


index: seed
	docker compose exec app python scripts/index_knowledge.py
	docker compose exec app python scripts/rebuild_memory_index.py

check-data:
	docker compose exec app python tools/validate_data.py

test: check-data
	docker compose exec app python -m pytest -q tests

eval:
	docker compose exec app python scripts/evaluate.py --config $(CONFIG) --split eval --runs 2

load:
	docker compose exec app python scripts/load_test.py --config $(CONFIG) --concurrency $(CONCURRENCY) --requests 30
