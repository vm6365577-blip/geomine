# GeoMine validation report

IOCG prospectivity for the Tennant Creek – Mount Isa region. Track: AI/ML.

## 1. Summary

GeoMine ranks every 2 km cell of the region by how much it looks like the places where iron oxide copper-gold (IOCG) deposits have been found. Geoscience Australia's proxy rasters become per-cell features. The 29 cells that hold known IOCG deposits are the labels. A transparent baseline and three trained models are tested on 50 km blocks of ground they never saw. The main model, monotone gradient boosting, reaches AUC 0.949 and finds 26 of the 29 deposit cells in the top 10% of the area, where Geoscience Australia's comprehensive map finds 16. With so few positives the folds vary a lot, and three deposits are clearly missed (section 7).

## 2. Data inventory

The two files are the IOCG assessment package (eCat 130587, 98 MB) and the deposit compilation (eCat 149917, 1 MB). Every layer, with its type, coordinate system, size, resolution, value range and role, is listed in `reports/inventory.csv`.

| What | Count | Role |
|---|---|---|
| Proxy rasters | 31: source 7, energy 8, pathway 5, deposition 11 | Model features (30 used: T1A is an exact copy of S4) |
| GA potential maps: comprehensive and coverage, final plus 4 components each | 10 | Comparison only, never a feature or label |
| Blank template raster | 1 | Sets the data footprint for the grid |
| Investigation area polygon | 1 | Not used: it would cut off Starra, SWAN, Mount Elliott and Kalman |
| File geodatabases | 2 | Would not open (GDAL error); the same layers were read from the package's GeoTIFF copies |

All rasters are GDA94 geographic (EPSG:4283), 10,465 × 9,007 pixels of about 90 m.

## 3. Labels

| Filter (`reports/label_counts.csv`) | Left |
|---|---|
| All deposits in Appendix A | 1,094 |
| Valid coordinates | 1,069 |
| Principal deposit group "Iron oxide copper-gold" | 43 |
| Plus IOCG in a later deposit group (supergene or skarn overprints, such as Nobles Nob) | 47 |
| Inside GA's data footprint | 32 |
| One positive per 2 km cell | **29 cells** |

The 15 IOCG deposits outside the grid, such as Osborne, are not labels. They are used only to keep targets at least 10 km from any known deposit.

## 4. Method

**Grid and features.** The grid uses 2 km cells in GDA94 Australian Albers (EPSG:3577), which is equal-area. Only cells on GA's data footprint are kept: 191,721 cells, against the brief's rough 330,000 for the whole bounding box. Each 90 m proxy is area-averaged onto a cell, so a yes/no zone becomes the share of the cell inside it (0–1). The build stops with an error on values outside 0–1, missing values, a wrong row count, or a GA map among the features.

**Baseline.** Each component is the mean of its proxies, scaled 0–1. The score is 100 × the equal-weight geometric mean of the four components, so one missing ingredient pulls it down sharply. The weights are equal because GA's own weights were tuned with knowledge of the deposits.

**Trained models.** The models are logistic regression, gradient boosting, and monotone gradient boosting, where more of any proxy can only raise the score. All are trained positive versus unlabelled. Unlabelled cells within 4 km of a deposit are left out of training, because they may be unmapped extensions of it rather than barren ground.

**Validation.** The region is cut into 50 × 50 km blocks, split into 5 folds with the positives spread across them. Scores are ranked within each held-out fold before pooling, so "top 10% of area" always means unseen ground. Unlabelled cells count as negatives, so every metric here is a lower bound.

**Uncertainty and explanations.** Uncertainty is the spread of a cell's percentile across the five fold models. Exact Shapley values split each score into its four components. They add up to the score minus the score of a cell with nothing favourable, and a test checks this.

| Leakage rule | Enforced by |
|---|---|
| 1. GA maps never a feature or label | A separate file; the feature build fails if one appears |
| 2. No features from deposit locations | Features are GA proxies only; deposit distance only filters targets |
| 3. Headline metrics from block CV | Every table below; random CV only as a contrast |
| 4. Nothing fitted on labels sees the test block | The 4 km training mask uses only that fold's training labels, with a test |

## 5. Validation results

| Model | AUC | Fold SD | Top 5% of area | Top 10% | Top 20% |
|---|---|---|---|---|---|
| **Monotone gradient boosting (main)** | **0.949** | 0.12 | 22 / 29 | 26 / 29 | 28 / 29 |
| Equal-weight baseline | 0.900 | 0.11 | 15 / 29 | 21 / 29 | 23 / 29 |
| Gradient boosting | 0.900 | 0.24 | 16 / 29 | 20 / 29 | 26 / 29 |
| Logistic regression | 0.862 | 0.17 | 18 / 29 | 19 / 29 | 22 / 29 |
| GA comprehensive map | 0.879 | 0.11 | 14 / 29 | 16 / 29 | 25 / 29 |
| GA coverage map | 0.799 | 0.11 | 11 / 29 | 11 / 29 | 12 / 29 |

![Success-rate curves, 50 km spatial block CV](reports/figures/success_rate.png)

**Monotone constraints are the biggest gain.** The unconstrained model scores 0.900 with twice the fold spread. The difference is mostly one fold: on the hard fold 0, unconstrained boosting falls to 0.43 while the monotone model holds 0.70. The main model beats GA's comprehensive map in all 5 folds. The baseline, which uses no deposit knowledge, also beats GA's map at 10% of area (21 against 16).

**Random CV, as a contrast only.** With random splits the main model scores 0.979 and plain boosting 0.976. Plain boosting loses the most under block CV (0.976 to 0.900), so it was partly memorising neighbouring cells.

**Ablations.** Removing the exploration-biased layers (S4 ironstones, T1A, S5 alteration), which exist partly because people explored near known deposits, drops the main model from 0.949 to 0.922. Part of its edge is that bias, but most is not. Removing one component at a time from logistic regression (0.862) hurts most for source (0.760) and pathway (0.799), then energy (0.847) and deposition (0.889).

**How much to trust it.** Folds hold 3 to 12 deposits each, and the main model's fold AUCs range from 0.70 to 0.99. Gaps of a few hundredths between models are within that noise.

## 6. Top 10 greenfield targets

The best cells at least 10 km from any known IOCG deposit and 20 km from each other (`GET /targets`):

| Rank | Lat, lon | Score | Nearest known deposit | Confidence |
|---|---|---|---|---|
| 1 | −19.889, 134.830 | 99.5 | Golden Forty, 58 km | High |
| 2 | −19.428, 134.475 | 99.3 | Mauretania, 23 km | High |
| 3 | −19.921, 134.024 | 99.1 | Chariot/Malbec West, 31 km | High |
| 4 | −19.699, 134.423 | 98.9 | Golden Forty, 11 km | High |
| 5 | −19.599, 133.885 | 98.9 | White Devil, 15 km | High |
| 6 | −20.232, 134.742 | 98.6 | Nobles Nob, 75 km | High |
| 7 | −19.328, 133.957 | 98.5 | Orlando, 14 km | High |
| 8 | −21.362, 138.908 | 98.5 | Kalman, 115 km | Medium |
| 9 | −21.247, 139.056 | 98.5 | Kalman, 97 km | Medium |
| 10 | −20.460, 140.554 | 97.3 | Ernest Henry, 15 km | Medium |

All ten rank in the top 0.3% of the region. Seven sit around Tennant Creek, two south-west of Mount Isa and one north of Cloncurry.

**Why they rank high.** For all ten, the layer whose removal lowers the score most is mafic intrusions or underplating in the deep crust (D3, energy). The lithospheric block boundary zone (pathway) is in the top three drivers of every target. The third driver is mapped ironstones for six targets, fertile metasomatised mantle for three, and nearby felsic intrusions for one.

**Read with care.** The list leans on one deep-crust layer, so if that layer is wrong somewhere, several targets are wrong together. Mapped ironstones is exploration-biased, so six targets owe part of their score to ground already looked at. Targets 8–10 are under cover with no mapped surface geology, which is why their confidence is medium.

## 7. Failure analysis

26 of the 29 deposit cells rank at the 90th percentile or higher on unseen ground. The three that do not are all in fold 0:

| Deposit | Our held-out percentile | GA's percentile | Source / energy / pathway / deposition | Geology mapped |
|---|---|---|---|---|
| **Explorer 142** (west of Tennant Creek) | 50 | 94 | 0.20 / 0.78 / 0.30 / 0.00 | Yes |
| **Kalman** (south-east of Mount Isa) | 80 | 24 | 0.20 / 0.07 / 0.11 / 0.00 | No |
| **Mount Colin** (between Mount Isa and Cloncurry) | 80 | 84 | 0.20 / 0.07 / 0.15 / 0.59 | No |

**Explorer 142** is the one clear loss to GA's map. It has strong energy, weak pathway, and no deposition proxy. Most training deposits pair energy with a strong pathway signal, so the model likely learned to expect both, and a cell with energy alone lands mid-table. The app flags this cell: its fold models disagree by 20 percentile points, so its confidence drops.

**Kalman and Mount Colin** sit under cover, with no mapped geology and weak energy and pathway. Mount Colin's strong deposition signal is not enough on its own. GA's map misses Kalman too.

**What it means.** Fold 0 holds only these three deposits and is the hardest fold for both maps: our AUC there is 0.70 and GA's is 0.67. The final model, trained on all deposits, puts all three at the 97th percentile or higher, which is why only held-out numbers are reported. The misses point to two gaps: deposits without the usual pathway signal, and ground under cover. Both need new data, such as national gravity and magnetics, rather than more tuning.

## 8. AI analyst evaluation

`make eval` runs the brief's ten acceptance questions through `POST /ask` with Groq's `openai/gpt-oss-120b`. The latest run passed 10 of 10, and 99 of 99 numbers in the answers were traced to a tool result. Grading uses fixed rules plus the automatic number check, with no LLM judge. Results, transcripts and the history of all six runs are in `eval/`.

## 9. Limits and next steps

- 29 positives make model gaps under about 0.05 AUC unreliable.
- Our map and GA's are built from the same GA proxies. The difference is the weighting, not new data.
- Next: larger blocks and leave-one-region-out folds, open gravity and magnetics for ground under cover, and the three misses above as the first test of any new feature.

Contains data from Geoscience Australia, licensed under CC BY 4.0.
