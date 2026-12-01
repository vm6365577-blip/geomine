PY ?= .venv/bin/python

.PHONY: all data models test

all: data models

# Part 1: raw downloads -> inventory, grid, labels
data:
	$(PY) scripts/download.py
	$(PY) -m src.geomine.inventory
	$(PY) -m src.geomine.grid
	$(PY) -W ignore -m src.geomine.labels
	$(PY) scripts/plot_labels.py
	$(PY) -m src.geomine.features

# Part 3: baseline + ML models, 50 km spatial block CV, scores and validation reports
models:
	$(PY) -W ignore -m src.geomine.validate

test:
	$(PY) -m pytest -q
