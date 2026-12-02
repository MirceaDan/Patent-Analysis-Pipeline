<img width="860" height="520" alt="fig1_system_architecture" src="https://github.com/user-attachments/assets/a5bf4101-182c-4923-b6eb-cd116649537d" /># Patent Analysis Pipeline (M/P/R/I)

## System Architecture!<svg xmlns="http://www.w3.org/2000/svg" width="860" height="520" font-family="Times New Roman,serif" font-size="14">
<defs><marker id="a" markerWidth="10" markerHeight="8" refX="9" refY="4" orient="auto"><path d="M0,0L10,4L0,8z"/></marker></defs>
<rect width="860" height="520" fill="white"/>
<rect x="60" y="40" width="230" height="64" fill="white" stroke="black" stroke-width="2"/>
<text x="175.0" y="67" text-anchor="middle" font-weight="bold">Patent record input</text>
<text x="175.0" y="87" text-anchor="middle" font-size="12">title, abstract, owner metadata</text>
<text x="286" y="34" text-anchor="end">100</text>
<rect x="60" y="130" width="230" height="64" fill="white" stroke="black" stroke-width="2"/>
<text x="175.0" y="157" text-anchor="middle" font-weight="bold">Figure acquisition</text>
<text x="175.0" y="177" text-anchor="middle" font-size="12">crawler: figure images</text>
<text x="286" y="124" text-anchor="end">110</text>
<rect x="60" y="220" width="230" height="64" fill="white" stroke="black" stroke-width="2"/>
<text x="175.0" y="247" text-anchor="middle" font-weight="bold">Vision-language model</text>
<text x="175.0" y="267" text-anchor="middle" font-size="12">figure descriptions</text>
<text x="286" y="214" text-anchor="end">120</text>
<rect x="330" y="130" width="230" height="64" fill="white" stroke="black" stroke-width="2"/>
<text x="445.0" y="157" text-anchor="middle" font-weight="bold">Semantic evidence extraction</text>
<text x="445.0" y="177" text-anchor="middle" font-size="12">concepts, relations, roles, spans</text>
<text x="556" y="124" text-anchor="end">200</text>
<rect x="330" y="250" width="230" height="64" fill="white" stroke="black" stroke-width="2"/>
<text x="445.0" y="277" text-anchor="middle" font-weight="bold">Concept lattice (FCA)</text>
<text x="445.0" y="297" text-anchor="middle" font-size="12">patents x concepts</text>
<text x="556" y="244" text-anchor="end">300</text>
<rect x="330" y="370" width="230" height="64" fill="white" stroke="black" stroke-width="2"/>
<text x="445.0" y="397" text-anchor="middle" font-weight="bold">M/P/R/I classifier</text>
<text x="445.0" y="417" text-anchor="middle" font-size="12">four category scores</text>
<text x="556" y="364" text-anchor="end">400</text>
<rect x="600" y="130" width="230" height="64" fill="white" stroke="black" stroke-width="2"/>
<text x="715.0" y="157" text-anchor="middle" font-weight="bold">Technical capability graph</text>
<text x="715.0" y="177" text-anchor="middle" font-size="12">company-level aggregation</text>
<text x="826" y="124" text-anchor="end">500</text>
<rect x="600" y="250" width="230" height="64" fill="white" stroke="black" stroke-width="2"/>
<text x="715.0" y="277" text-anchor="middle" font-weight="bold">Organizational inference</text>
<text x="715.0" y="297" text-anchor="middle" font-size="12">candidate structures, abstention</text>
<text x="826" y="244" text-anchor="end">600</text>
<rect x="600" y="370" width="230" height="64" fill="white" stroke="black" stroke-width="2"/>
<text x="715.0" y="397" text-anchor="middle" font-weight="bold">Provenance store</text>
<text x="715.0" y="417" text-anchor="middle" font-size="12">patent / passage / figure links</text>
<text x="826" y="364" text-anchor="end">700</text>
<line x1="175.0" y1="104" x2="175.0" y2="130" stroke="black" stroke-width="2" marker-end="url(#a)"/>
<line x1="175.0" y1="194" x2="175.0" y2="220" stroke="black" stroke-width="2" marker-end="url(#a)"/>
<line x1="290" y1="252.0" x2="330" y2="162.0" stroke="black" stroke-width="2" marker-end="url(#a)"/>
<polyline points="290,72 310,72 310,150 330,150" fill="none" stroke="black" stroke-width="2" marker-end="url(#a)"/>
<line x1="445.0" y1="194" x2="445.0" y2="250" stroke="black" stroke-width="2" marker-end="url(#a)"/>
<line x1="445.0" y1="314" x2="445.0" y2="370" stroke="black" stroke-width="2" marker-end="url(#a)"/>
<line x1="560" y1="162.0" x2="600" y2="162.0" stroke="black" stroke-width="2" marker-end="url(#a)"/>
<line x1="715.0" y1="194" x2="715.0" y2="250" stroke="black" stroke-width="2" marker-end="url(#a)"/>
<line x1="560" y1="402" x2="600" y2="402" stroke="black" stroke-width="2" marker-end="url(#a)"/>
<polyline points="830,162 845,162 845,402 830,402" fill="none" stroke="black" stroke-width="2" marker-end="url(#a)"/>
<text x="430" y="500" text-anchor="middle" font-size="18" font-weight="bold">FIG. 1</text></svg>[Uploading fig1_system_architecture.svg…]()

## What is this?

A pipeline for analysing patents by the organisational capability they describe, using four **independent binary roles**:

| Label | Column | Meaning |
|---|---|---|
| **M** | `F_MONITOR_REPRESENT` | Monitor / represent |
| **P** | `F_PREDICT_SIMULATE` | Predict / simulate |
| **R** | `F_RECOMMEND_DECIDE` | Recommend / decide |
| **I** | `F_INTERVENE_CONTROL` | Intervene / control |

Each label is `Y`, `N` or unknown (`U`). `U` is never treated as `N`. A patent can have any combination of roles, so there is no softmax over labels.

Components:

| Path | Purpose |
|---|---|
| `database/` | Raw patent exports (28,431 rows) and annotation sheet |
| `scripts/build_master_dataset.py` | Builds the canonical family-level master dataset (28,311 families, 600 annotated) into `master_dataset/` |
| `scripts/enrich_patent_figures.py`, `vlm_local.py` | Retrieves patent figures (Google Patents) and describes them with a vision-language model (VLM) |
| `scripts/integrate_figure_descriptions.py`, `audit_training_dataset.py` | Merges descriptions and audits the training set |
| `mpri_baseline/` | Baseline classifiers (TF-IDF + logistic regression, masked loss) and experiments |
| `patent_mpri/` | Stdlib-only prototype of the formal-concept-analysis formulation in `patent_organizational_inference_math .tex/.pdf` |
| `docker/` | GPU container for the figure/VLM crawler |
| `docs/` | Detailed docs (`BASELINE_EXPERIMENTS.md`, `FIGURE_ENRICHMENT.md`, `IMPLEMENTATION.md`, audits) |
| `experiments/` | Experiment outputs (config, splits, predictions, metrics, logs, checkpoints) |

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-baseline.txt     # scikit-learn, pandas, numpy, joblib
pip install pytest                           # for tests
```

Optional, only for local VLM figure description (`--vlm-backend local`):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu132   # pick your CUDA build
pip install -r requirements-vlm-local.txt
```

Alternatively use Docker (GPU, read-only repo mount): `docker/run.sh build`, then `docker/run.sh gpu-check`.

For the API VLM backend set `PATENT_VLM_BASE_URL`, `PATENT_VLM_MODEL`, `PATENT_VLM_API_KEY` (OpenAI-compatible endpoint).

## How to run

```bash
# 1. Build the master dataset from database/*.csv  ->  master_dataset/
python scripts/build_master_dataset.py

# 2. (Optional) Figure enrichment: dry run, then real crawl
python scripts/enrich_patent_figures.py --dry-run --sample 40 --seed 20261123
python scripts/enrich_patent_figures.py --vlm-check
# or via Docker: docker/run.sh crawl <args>

# 3. Merge figure descriptions and audit the training data
python scripts/integrate_figure_descriptions.py && python scripts/audit_training_dataset.py

# 4. Baseline experiments (~1 min, CPU only)
python -m mpri_baseline.run_experiments --out experiments/baseline_v1
python -m mpri_baseline.run_experiments --out experiments/baseline_v1_assignee_groups --group-mode assignee

# 5. Tests
python -m pytest tests -q

# FCA prototype on synthetic data
python examples/run_synthetic_example.py
```

See `docs/FIGURE_ENRICHMENT.md` for crawler options, outputs and statuses.

## Experiment design

- **Data**: 28,311 families; 600 annotated (labels M/P/R/I = Y/N/U). 598 are *eligible* (title + abstract present, at least one known label). 23 eligible families have usable figure descriptions (90 descriptions) from a pilot VLM run.
- **Model**: one logistic regression per label on TF-IDF features (word 1–2-grams, `min_df=2`, max 50k, sublinear, fit on train only); `class_weight=balanced`; trained and scored on **known** labels only (mask). Never used as features: `adm_*`, `ann_*`, assignee, claims, citations, ids.
- **Model selection**: C ∈ {0.1, 1, 10, 100} by validation macro average precision; threshold 0.5.
- **Splits**: 20 repeats (seeds 2026–2045), `StratifiedGroupKFold(5)` → ~60/20/20 train/val/test, same split reused for all experiments. Sensitivity run groups families by shared assignee.
- **Experiments**
  - **A**: text, all 598 families
  - **B**: text, the 23 image-subset families
  - **C**: text + image descriptions, same 23 families and splits as B
  - **A on BC-test**: model A scored on exactly the B/C test families

## Experiment logs

| Run | Output dir | Grouping | Log |
|---|---|---|---|
| `baseline_v1` | `experiments/baseline_v1/` | each family its own group | `experiments/baseline_v1/run.log` |
| `baseline_v1_assignee_groups` | `experiments/baseline_v1_assignee_groups/` | families sharing an assignee grouped | `experiments/baseline_v1_assignee_groups/run.log` |

Each directory contains `config.json`, `splits.csv`, `predictions_{A,B,C,A_on_BC_test}.csv`, `metrics.json`, `results.md` (per-label tables) and `checkpoints/*.joblib`.

Chronology of the work:

1. Read the mathematical spec and implemented the stdlib-only FCA prototype `patent_mpri/` (synthetic data only; no accuracy claimed). Assistant session log: `BMF_Claude_Sonnet_5_5_log.txt`.
2. Built and audited the master dataset (`master_dataset/build_summary.json`, `annotation_join_report.md`, `docs/DATASET_AUDIT.md`).
3. Built the figure retrieval + VLM description pipeline and ran a pilot on a diversity-selected US/DE subset.
4. Audited the training dataset (`docs/TRAINING_DATASET_AUDIT.md`).
5. Ran baselines A/B/C (`baseline_v1`) and the assignee-grouped sensitivity run.

## Experimental results

Pooled test predictions over 20 repeats (default grouping, `baseline_v1`):

| Exp | Test rows | Macro AP | Macro F1 | Micro F1 | Macro ROC-AUC |
|---|---|---|---|---|---|
| A | 2399 | 0.671 | 0.637 | 0.668 | 0.767 |
| A on BC-test | 97 | 0.416 | 0.294 | 0.392 | 0.568 |
| B | 97 | 0.261 | 0.246 | 0.314 | 0.445 |
| C | 97 | 0.294 | 0.307 | 0.358 | 0.520 |

Experiment A per label (AP / F1): M 0.808 / 0.751, P 0.662 / 0.632, R 0.598 / 0.576, I 0.615 / 0.590.

Sensitivity run (`baseline_v1_assignee_groups`):

| Exp | Test rows | Macro AP | Macro F1 | Micro F1 | Macro ROC-AUC |
|---|---|---|---|---|---|
| A | 2400 | 0.659 | 0.605 | 0.638 | 0.752 |
| A on BC-test | 183 | 0.507 | 0.309 | 0.477 | 0.585 |
| B | 170 | 0.441 | 0.248 | 0.334 | 0.506 |
| C | 170 | 0.430 | 0.242 | 0.329 | 0.504 |

### Findings

- **Text-only baseline (A)** is clearly above chance (macro AP 0.67, ROC-AUC 0.77). M is easiest; R and I are hardest.
- **A vs B** differs mainly because B trains on only 8–13 families (near-chance ROC-AUC). The fairer comparison, A on BC-test vs B, shows B is 0.155 macro AP lower (CI −0.30 … −0.01): more data helps.
- **B vs C** (image descriptions): macro AP +0.033 (CI −0.017 … 0.084), macro F1 +0.061 (CI −0.015 … 0.132). All aggregate CIs include 0, P gets worse, and the effect disappears under assignee grouping. **No evidence that image descriptions help.**

### Limitations

- The image subset has 23 families (3 positive R, 3 positive I): per-label B/C numbers are noise.
- Repeats are not independent; CIs resample families only.
- The subset is diversity-selected and US/DE-only; descriptions are unreviewed output of a 3B VLM.
- Sampling was stratified by assignee, so scores are optimistic for unseen assignees (assignee-grouped A: macro AP 0.659 vs 0.671).
- The mapping `F_*` → M/P/R/I is inferred; probabilities are uncalibrated.

### Next steps

Describe more families (and close the CN-only gap via PatBase/OPS), human-review a sample of descriptions, then re-run B vs C on ≥ ~150 families.
