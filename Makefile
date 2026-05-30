.PHONY: install ingest features train backtest dashboard test lint db-up db-down db-reset clean

install:
	pip install -e ".[dev]"

db-up:
	docker-compose up -d db
	@echo "Waiting for DB..." && sleep 3

db-down:
	docker-compose down

db-reset:
	docker-compose down -v
	docker-compose up -d db
	@sleep 3
	@echo "DB reset complete"

ingest:
	python -m app.ingestion.ingestion_runner

features:
	python -m app.features.base

train:
	python -m app.models.hmm_regime_model
	python -m app.models.lightgbm_spread_decay
	python -m app.models.lightgbm_spread_reversal
	python -m app.models.lightgbm_non_executability

backtest:
	python -m app.backtest.simulator

research:
	python -m app.research.findings_generator

dashboard:
	streamlit run dashboard/streamlit_app.py

api:
	uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --reload

up:
	docker-compose up --build

down:
	docker-compose down

test:
	pytest tests/ -v --tb=short

lint:
	ruff check app/ dashboard/ tests/

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete
	find . -name "*.pyo" -delete
