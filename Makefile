.PHONY: dev test lint

dev:
	docker compose up --build

test:
	npm test
	cd ml-service && python -m pytest tests

lint:
	npm run lint
	python -m ruff check ml-service

