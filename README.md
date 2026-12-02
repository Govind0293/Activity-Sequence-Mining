# Activity Sequence Mining for Infrastructure Projects

A Python pipeline and Streamlit dashboard for exploring monitoring-event sequences that may provide early warning of infrastructure milestone delays. The workflow cleans project data, builds chronological event sequences, mines frequent patterns with PrefixSpan, ranks warning patterns, compares them with machine-learning baselines, and saves analysis artifacts.

> **Dataset notice:** The included data is synthetic and intended for research, education, and pipeline demonstration. It does not describe real projects, companies, locations, or people. See [`data/raw/README.md`](data/raw/README.md) for its data dictionary and generation notes.

## Requirements

- Python 3.10 or newer
- pip

Install the packages from the project root:

```powershell
python -m pip install -r requirements.txt
```

## Run the pipeline

From the project root, run all stages in order:

```powershell
python src/run_pipeline.py
```

The pipeline reads source files from `data/raw/`, writes cleaned and sequence data to `data/processed/`, saves reports and figures under `outputs/`, and saves trained model bundles under `models/`. Run it from the beginning when regenerating artifacts because later stages use objects created by earlier stages.

## Launch the dashboard

After the pipeline has generated its artifacts, start the dashboard:

```powershell
python -m streamlit run app.py
```

The dashboard provides project portfolio and delay summaries, activity and event analysis, PrefixSpan pattern exploration, early-warning rankings, support/confidence/lift metrics, warning lead-time analysis, and out-of-sample validation results. Sidebar filters let you narrow the data by project, activity, event, delay status, and sequence content.

## Workflow stages

The runner executes these Python modules in order from `src/infra_pipeline/stages/`:

1. `01_inspection` — inspect source schemas and data quality
2. `02_eda` — exploratory analysis and charts
3. `03_cleaning` — clean and prepare input tables
4. `04_delay_outcome` — label milestone delay outcomes
5. `05_baseline` — establish non-sequential baselines
6. `06_sequences` — construct chronological milestone event sequences
7. `07_prefixspan` — mine frequent event patterns
8. `08_early_warning` — rank candidate warning patterns
9. `09_validation` — evaluate patterns on a held-out split
10. `10_model_comparison` — compare sequential and tabular models
11. `11_save_models` — save fitted models and rule metadata

The primary significant-delay threshold is 7 days. Sequence construction excludes milestone-slippage outcome events by default to reduce target leakage; the stage settings are documented in the source modules.

## Project layout

```text
app.py                         Streamlit dashboard
requirements.txt               Python dependencies
src/run_pipeline.py            End-to-end pipeline runner
src/infra_pipeline/stages/     Ordered analysis stages
data/raw/                      Synthetic source data and documentation
data/processed/                Cleaned tables and sequence data
outputs/                       Charts, reports, and validation artifacts
models/                        Trained model bundles and PrefixSpan rules
```

The source notebook workflow had environment-specific Colab, Drive, and tunnel steps. This project runs locally with project-relative paths; no notebook upload or public tunnel is needed.
