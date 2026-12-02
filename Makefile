PY ?= .venv/bin/python

.PHONY: all setup data models test serve

all: setup data models

# Python 3.12 venv with pinned libraries (rasterio/pyogrio wheels bundle GDAL >= 3.7)
setup: .venv/.installed
.venv/.installed: requirements.txt
	uv venv -q --python 3.12 .venv
	uv pip install -q --python .venv -r requirements.txt
	touch $@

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
	$(PY) -m src.geomine.explain

test:
	$(PY) -m pytest -q

# API + map on http://localhost:8000 (map at /, interactive API docs at /docs)
serve:
	$(PY) -m uvicorn src.geomine.api:app --port 8000
