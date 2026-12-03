# GeoMine: IOCG prospectivity for the Tennant Creek – Mount Isa region

**Track: AI/ML.** I went deep on modelling, validation and the analyst's evaluation.

GeoMine ranks every 2 km cell of the Tennant Creek – Mount Isa region by how much it looks like the places where iron oxide copper-gold (IOCG) deposits have been found. It turns Geoscience Australia's 31 mineral-system proxy rasters (source, energy, pathway, deposition) into one feature table. It then trains a monotone gradient-boosting model against the 29 grid cells that hold known IOCG deposits, and validates it with 50 km spatial block cross-validation. On held-out blocks the main model reaches AUC 0.949 and finds 26 of the 29 deposit cells in the top 10% of the area; Geoscience Australia's own map finds 16. Every cell's score is split exactly into the four mineral-system components. A FastAPI service serves scores, explanations and targets to a satellite map, and an AI analyst answers questions using only the API's own results, with every number checked.

The validation report is in [REPORT.md](REPORT.md). It covers the data inventory, labels, method, results, top 10 targets and failure analysis.

Contains data from Geoscience Australia, licensed under CC BY 4.0.

## Setup

You need `make`, [uv](https://docs.astral.sh/uv/) (it fetches Python 3.12), an internet connection and about 5 GB of free disk.

```bash
git clone https://github.com/vm6365577-blip/geomine.git && cd geomine
make all                  # venv, downloads both GA files, builds grid, labels, features, models, reports (~10 min)
cp .env.example .env      # optional: add LLM_API_KEY to switch on the AI analyst
make serve                # map at http://localhost:8000, API docs at http://localhost:8000/docs
```

Or with Docker, which builds the data on its first start (about 9 minutes) and reuses it afterwards:

```bash
docker compose up         # same map and API at http://localhost:8000
```

On Windows, use Docker Desktop with the command above, or run the `make` steps inside WSL. The Makefile expects a Unix shell, so it does not run in plain PowerShell or CMD. Windows line endings from a Git checkout are fine: the image builds and all tests pass with them.

The app works fully without an LLM key. Only the analyst panel then reports that it is unavailable.

## Tests and evaluation

```bash
make test                 # 65 tests; they read the built data, so run `make all` first
make eval                 # the ten analyst acceptance questions against the live LLM (needs LLM_API_KEY)
```

`eval/results.md` holds the latest run: 10 of 10 passed, and 99 of 99 numbers in the answers were traced to a tool result. `eval/README.md` explains how each question is graded and the history of runs.

## Architecture

```mermaid
flowchart LR
  subgraph Pipeline["make all"]
    A["GA package + deposit list<br/>scripts/download.py"] --> I["inventory.py<br/>every layer tagged"]
    I --> G["grid.py<br/>191,721 cells, 2 km, EPSG:3577"]
    G --> L["labels.py<br/>29 positive cells"]
    G --> F["features.py<br/>31 proxies, 0-1"]
    F --> GA["ga_maps.parquet<br/>GA's maps, comparison only"]
    F --> V["validate.py<br/>50 km block CV, final models"]
    L --> V
    V --> X["explain.py<br/>exact Shapley per cell"]
  end
  X --> API["api.py (FastAPI)<br/>/cell /explain /targets /area<br/>/compare /layers /meta /ask"]
  GA -. comparison .-> API
  API --> UI["static/index.html<br/>MapLibre globe, satellite"]
  API --> AN["analyst.py<br/>LLM tool calls + number check"]
  AN -- tools = the API's own routes --> API
```

| Path | What it does |
|---|---|
| `scripts/download.py` | Fetches the two GA files and unzips the GeoTIFF copies |
| `src/geomine/inventory.py` | Lists every layer with its role: feature, GA baseline or boundary |
| `src/geomine/grid.py` | Builds the 2 km equal-area grid on GA's data footprint |
| `src/geomine/labels.py` | Filters the deposit list to IOCG and snaps it to cells, logging counts per step |
| `src/geomine/features.py` | Area-averages each proxy onto the grid, and GA's maps into a separate file; fails loudly on bad ranges or GA leakage |
| `src/geomine/models.py` | Equal-weight baseline, logistic regression, gradient boosting, monotone gradient boosting |
| `src/geomine/validate.py` | Spatial block CV, metrics, ablations, success-rate curves, final scores |
| `src/geomine/explain.py` | Component contributions, top drivers, limiting factors, data coverage |
| `src/geomine/api.py` | HTTP API, map layers as PNGs, the `/ask` endpoint |
| `src/geomine/analyst.py` | The LLM tool-calling loop, timeouts and retry, grounding check |
| `eval/run_eval.py` | The ten acceptance questions, rule-graded |

## Results (50 km spatial block CV, 29 deposit cells)

| Model | AUC | In top 5% of area | In top 10% | In top 20% |
|---|---|---|---|---|
| **Monotone gradient boosting (main)** | **0.949** | 22 | 26 | 28 |
| Equal-weight baseline | 0.900 | 15 | 21 | 23 |
| Gradient boosting | 0.900 | 16 | 20 | 26 |
| Logistic regression | 0.862 | 18 | 19 | 22 |
| GA comprehensive map (comparison) | 0.879 | 14 | 16 | 25 |
| GA coverage map (comparison) | 0.799 | 11 | 11 | 12 |
| Main model without exploration-biased layers | 0.922 | 18 | 23 | 26 |

Random cross-validation gives the main model 0.979, shown only as a contrast: neighbouring cells leak into each other. The full table, with per-fold spread and the component ablations, is in `reports/validation.csv`. The curves are in `reports/figures/success_rate.png`.

## Decisions and trade-offs

- **Grid.** 2 km cells in GDA94 Australian Albers (EPSG:3577), which is equal-area, so every cell covers the same ground. GA's proxies are mostly 2.5–75 km buffers, so finer cells add rows, not information.
- **Labels.** Deposits whose principal group is IOCG (43), plus 4 whose IOCG character appears in a later deposit group, such as Nobles Nob. Of these 47, 32 fall inside GA's data footprint, in 29 unique cells. The counts for each step are in `reports/label_counts.csv`.
- **Positive-unlabelled training.** A cell with no known deposit is "unknown", not "barren". Unlabelled cells within 4 km of a deposit are left out of training. Inside cross-validation this mask uses only that fold's training labels (leakage rule 4, with a test).
- **Monotone constraints.** Every GA proxy marks a favourable ingredient, so the main model may only raise the score as a proxy increases. This beat unconstrained boosting (0.949 against 0.900) and keeps explanations geologically sensible.
- **Equal-weight baseline.** GA's expert weights were tuned while making a map that already knew where the deposits were, so the transparent baseline uses equal weights instead.
- **Fair metrics.** Scores are ranked within each held-out fold before pooling, so "top 10% of area" means the top 10% of unseen ground. Unlabelled cells count as negatives, so AUC and capture are lower bounds.
- **Uncertainty.** The spread of a cell's percentile across the five fold models. Together with whether surface geology is mapped there, it sets each cell's confidence: high, medium or low.
- **Explanations.** Exact Shapley values over the four components, with "absent" meaning that component's proxies are set to zero. Contributions add up exactly to the score minus the score of a cell with nothing favourable, and a test checks this.
- **GA maps.** Kept in a separate file and used only for comparison: never a feature, never a label (leakage rule 1, checked at build time).
- **Analyst.** Groq's free tier running `openai/gpt-oss-120b`, through an OpenAI-compatible API, so any compatible provider works by changing `.env`. The model can only call the API's own routes. Every number in its answer must appear in those results, or it gets one chance to fix the answer, and the check is shown either way. There are 20 s per call, one retry and a 60 s limit per question.
- **Map.** MapLibre with globe projection over Esri satellite imagery. The page opens on the globe, flies to the study area, and only then fades in the data.

## Known limitations

- **29 positives is very few.** Fold AUC varies by about ±0.12, so differences of a few points between models are not reliable.
- **Exploration bias.** Some proxies, such as mapped ironstones and alteration, exist partly because people explored near known deposits. Removing them drops the main model from 0.949 to 0.922: it still works, but part of its edge is this bias.
- **Same inputs as GA.** Both maps are built from GA's proxies. The difference from GA's map comes from the weighting, learned from deposits rather than set by experts, not from new data.
- **Under cover.** Where young sediments hide the bedrock, the geology proxies are blank. Such cells are flagged with medium or low confidence, not corrected.
- **Grounding checks digits, not meaning.** A small number that appears somewhere in a tool result, such as 5, can be reused wrongly and still pass. This is documented in `eval/README.md`.
- **External services.** The map needs internet access for the MapLibre library, which is pinned with an integrity hash, and for the Esri tiles. The analyst needs an LLM key.
- **No browser tests.** The map page's JavaScript is tested by hand only.

## With another week

- Rerun the validation with 100 km blocks and leave-one-region-out folds, to see how stable the ranking is with so few positives.
- Feed the failure analysis back into the model: study the 3 deposit cells that fall outside the top 10%, and test whether an added open dataset, such as national gravity or magnetics, rescues them.
- Calibrate the score against a held-out deposit rate, so the ranking can carry an honest "how much better than random" statement.
- Run the analyst evaluation several times to measure how much its pass rate varies, and add an LLM-free check that every target it quotes really is in the `/targets` result.
- Add continuous integration, a p95 latency measurement for `/explain` and `/targets`, and Playwright tests for the map page.

## Sources

- Murr, J. et al. (2019). Iron oxide copper-gold (IOCG) mineral potential assessment for the Tennant Creek – Mt Isa region: geospatial data. Geoscience Australia (eCat 130587).
- Huston, D., Doublier, M. and Downes, P.M. (2021, 2024 update). Geological setting, age and endowment of major Australian mineral deposits: a compilation. Geoscience Australia Record 2021/20 (eCat 149917).

Contains data from Geoscience Australia, licensed under CC BY 4.0.
