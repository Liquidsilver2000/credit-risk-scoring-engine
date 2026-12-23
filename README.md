# Credit Risk Scoring Engine

**How much predicted 12-month default risk should a fictional lender accept—and what changes when that line moves?**

This standalone Streamlit project lets a viewer compare **10% and 20% maximum predicted risk** on a fixed synthetic sample, inspect a selected household's logistic score contributions, and measure the approval/risk trade-off. It is an **educational simulation**, not a real lending system.

![Populated Credit Risk Scoring Engine dashboard](assets/screenshots/dashboard.png)

## Guided experiment

1. Open the app directly to the populated dashboard.
2. Select **Open guided experiment**.
3. Compare accepted counts, observed accepted bad rates, Brier score, and ROC AUC at 10% and 20%.
4. Move the cutoff or select a household. Scores stay fixed unless **Generate fixed sample** is explicitly chosen.
5. Export filtered test records as CSV and reproducible settings as JSON.

![Guided 10% versus 20% experiment](assets/screenshots/experiment.png)

### Reproducible default findings

Seed **42**, **12,000** fictional households, **2,400** reserved test applications, logistic scorecard:

| Maximum predicted risk | Accepted | Approval rate | Observed accepted bad rate | Defaults in rejected group | Brier | ROC AUC |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 2,092 | 87.17% | 3.68% | 45 | 0.0453 | 0.7692 |
| 20% | 2,324 | 96.83% | 4.43% | 19 | 0.0453 | 0.7692 |

Moving from 10% to 20% adds **232 acceptances**. The accepted bad rate rises by about **0.75 percentage points**. These are synthetic observations, not monetary impact or a recommended policy.

## Workflow

```mermaid
flowchart LR
    A[Inputs<br/>seed · scale · cutoff] --> B[Preparation<br/>fixed split · train-only WOE]
    B --> C[Analysis<br/>scorecard · boosting · applicant terms]
    C --> D[Evaluation<br/>Brier · ROC AUC · calibration]
    D --> E[Compare<br/>10% vs 20% · CSV/JSON]
    E -. cutoff only; fixed predictions .-> A
```

Every workflow step exposes records, transformations, calculations, or measured results. A visible case-study dialog explains the executive summary, problem, data, method, current results, limitations, and experiment.

## Setup

Requires **Python 3.11**, CPU only. Runtime uses no network, keys, external fonts, or remote tiles. Dependency versions are pinned in `requirements.txt`; development tools are in `requirements-dev.txt`.

### Windows PowerShell

```powershell
cd credit-risk-scoring-engine
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

### Linux / macOS Bash

```bash
cd credit-risk-scoring-engine
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-dev.txt
python -m streamlit run app.py
```

## Verification

From the project root with the environment activated:

```bash
python -m pip check
python -m pytest -q
python -m ruff check .
jupyter execute --inplace notebooks/exploratory_analysis.ipynb
```

PowerShell uses the same commands after activation. The notebook begins with documented working-directory setup and imports the same local functions as the app. Tests cover reproducibility, schema, train-only frozen edges, finite zero-event bins, independent metric calculations, cutoff monotonicity, empty accepted groups, reset, exports, and Streamlit interactions.

## Project guide

```text
credit-risk-scoring-engine/
├── app.py                         # Streamlit workflow and accessible dialog
├── .streamlit/config.toml         # Offline launch and navy/cyan theme
├── data/generate_data.py          # Deterministic fictional population and splits
├── src/preprocessing.py           # Smoothed train-only WOE transformer
├── src/model.py                   # Logistic, boosting, and applicant explanations
├── src/evaluation.py              # Metrics, decisions, calibration, stress check
├── src/visualization.py           # Plotly charts with table alternatives
├── src/workflow.py                # Defaults, filters, CSV/JSON exports
├── notebooks/exploratory_analysis.ipynb
├── tests/                        # Unit and app interaction checks
├── docs/methodology.md            # Modeling decisions and measured findings
├── docs/data_dictionary.md        # Units, fields, noise, and edge cases
└── assets/screenshots/            # Genuine app captures
```

To materialize the default sample outside the app:

```bash
python -m data.generate_data --seed 42 --rows 12000 --output data/synthetic_applications.csv
```

Generated CSVs and model artifacts are ignored; source generators remain tracked.

## Methodology and limitations

See [methodology](docs/methodology.md) for formulas, leakage controls, metric definitions, and the stress-shift failure example. See the [data dictionary](docs/data_dictionary.md) for field-level definitions and generation assumptions.

The simulator contains no temporal drift, protected-class fairness analysis, reject inference, fraud process, or real deployment history. Real credit decisions require governance, legal and fairness review, temporal validation, monitoring, and monetary analysis that this educational project does not provide.
