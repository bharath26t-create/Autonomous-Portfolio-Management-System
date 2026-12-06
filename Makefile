.PHONY: install run test benchmark lint docker-build docker-run

UV ?= uv
IMAGE_NAME ?= yubi-challenge-ps5:latest

install:
	$(UV) sync --frozen --extra dev

run:
	$(UV) run --frozen --no-dev python -m src.main run --accounts 50 --days 504 --seed 2026

test:
	$(UV) run --frozen --extra dev pytest

benchmark:
	$(UV) run --frozen --no-dev python -m src.main benchmark --runs 3 --accounts 50 --days 504

lint:
	$(UV) run --frozen --extra dev ruff check src tests

docker-build:
	docker build -t $(IMAGE_NAME) .

docker-run: docker-build
	docker run --rm $(IMAGE_NAME)
