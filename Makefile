.PHONY: run test benchmark docker-build docker-run clean

PYTHON ?= python

run:
	$(PYTHON) run.py

test:
	$(PYTHON) -m unittest discover -s tests -v

benchmark:
	$(PYTHON) run.py --benchmark

docker-build:
	docker build -t yubi-illiquid-valuation:latest .

docker-run: docker-build
	docker run --rm yubi-illiquid-valuation:latest

clean:
	rm -rf outputs __pycache__ src/__pycache__ src/valuation_engine/__pycache__ tests/__pycache__ .pytest_cache
