PY ?= .venv/bin/python

.PHONY: all data test

all: data

# Part 1: raw downloads -> inventory, grid, labels
data:
	$(PY) scripts/download.py
	$(PY) -m src.geomine.inventory
	$(PY) -m src.geomine.grid
	$(PY) -W ignore -m src.geomine.labels
	$(PY) scripts/plot_labels.py
	$(PY) -m src.geomine.features

test:
	$(PY) -m pytest -q
