# RetailIQ · Sales forecasting and profit-risk analytics

RetailIQ is a Python and Streamlit dashboard for analyzing retail profitability, forecasting monthly sales and identifying order lines at risk of a loss. It combines historical model evaluation with business briefings grounded in computed metrics.

**Original study** · 9,994 order lines analyzed · **84.34%** holdout F1 · **0.9843** ROC-AUC · **29.5%** lower forecast RMSE than the seasonal naïve baseline

## Business problem and objectives

Revenue can grow while discounts, returns and unprofitable orders erode margins. RetailIQ helps retail analysts answer three questions before changing pricing or inventory plans.

- Which regions and product categories combine sales growth with healthy margins?
- How reliably can an analyst identify loss-making lines using information available at order time?
- Does a seasonal forecasting model improve on using the same month's sales from the previous year?

## Dashboard preview

The screenshots show the **synthetic demo** with 3,072 fictional order lines. The evaluation results below come from a separate private workbook.

![Desktop dashboard with sales trends, regional revenue and profitability metrics](docs/overview.jpg)

[View the mobile dashboard](docs/mobile.jpg) · [Run the demo locally](#installation-and-usage)

## Key features

- **Business performance** · Filter by region, category and year. Compare sales, margins, order-level returns and year-over-year growth.
- **Statistical analysis** · Explore discount–profit associations and compare regional order-profit distributions with assumption checks, effect sizes and Holm-adjusted pairwise tests.
- **Forecasting** · Compare seasonal naïve and Holt-Winters predictions, inspect residuals and review approximate 95% prediction intervals.
- **Machine learning** · Review unusual transactions flagged by Isolation Forest and inspect the loss classifier's precision, recall, feature importance and stability.
- **Business Health Index** · Rank peers on profitability, discount efficiency, return performance and growth. Change weights to see which rankings depend on business priorities.
- **Controlled AI insights** · Select a briefing focus and preview the aggregate facts. Pydantic validates structured responses and metric references. RetailIQ formats numbers locally and uses a deterministic fallback if generation or validation fails.

## System architecture

```mermaid
flowchart TD
    A[Private workbook] --> C[Validation and preparation]
    B[Synthetic generator] --> C
    C --> D[DuckDB snapshot]
    D --> E[Filtered KPIs and statistical analysis]
    D --> F[Sales forecasts and business health]
    D --> G[Offline classifier evaluation]
    E --> H[Streamlit dashboard]
    F --> H
    G --> H
    H --> I[Allowlisted aggregate metrics]
    I --> J[Local rules]
    I --> K[Optional provider in private mode]
    K --> L[Schema and reference validation]
    L -->|Invalid or unavailable| J
    L -->|Valid| M[Locally rendered briefing]
    J --> M
```

Preparation creates separate private and demo workspaces. A SHA-256 manifest checks that the dataset and reports belong together. Dashboard filters reuse read-only queries and saved classifier results without retraining the model.

## Key analytical and machine learning results

The original study covered **9,994 order lines across 5,009 orders** from January 2014 through December 2017. The final year was reserved for holdout evaluation.

| Analysis | Verified result | Business interpretation |
|---|---|---|
| Profit risk | **84.34% F1** and **0.9843 ROC-AUC** | The selected Random Forest identified 490 of 620 loss-making lines and raised 52 false alerts. |
| Monthly sales | **29.5% RMSE reduction** | Holt-Winters reduced 2017 forecast RMSE from 20,424.97 to 14,398.64 in workbook units. |
| Discount dependence | Validation F1 fell from 0.8452 to 0.4922 without discount | Performance depends heavily on knowing the offered discount. Changes to pricing policy warrant reevaluation. |
| Returns | **5.91%** of distinct orders | The 800 returned lines belonged to 296 unique orders. Counting lines would answer a different question. |

**Model selection.** Optuna tuned the forest on expanding annual validation folds with no overlapping orders. The forest won on validation F1. Logistic regression scored slightly higher on holdout F1 (84.52%). The original selection was retained to avoid choosing on the test year.

**Integration verification.** Gemini was **live-verified** on one aggregate business briefing. Six metric references passed validation. OpenAI was **mock-tested only**. The complete local suite passed **69 automated tests** with the private snapshot available.

## Technology stack

- **Data and statistics** · Python 3.11, pandas, NumPy, DuckDB, SciPy, Statsmodels
- **Machine learning** · scikit-learn, Optuna
- **Dashboard** · Streamlit, Altair, Matplotlib, Seaborn
- **AI and testing** · Google GenAI SDK, OpenAI SDK, Pydantic, pytest, Streamlit AppTest

## Installation and usage

### Synthetic demo

Run from the repository root with Python 3.11. The demo generates its own data and uses rule-based briefings only. No API keys or private files are required.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python prepare.py --demo
streamlit run demo_app.py --server.address 127.0.0.1
```

On macOS or Linux, replace the activation command with `source .venv/bin/activate`. Open the local URL printed by Streamlit. Subsequent launches need only the Streamlit command in the activated environment.

### Private analysis

Place an authorized workbook at `data/Retail-Supply-Chain-Sales-Dataset.xlsx`. Run the following in a separate process from the demo.

```powershell
python prepare.py
python -m analysis.audit
python -m pytest -q
streamlit run streamlit_app.py --server.address 127.0.0.1
```

Run `python -m pytest -q` without a private workbook to exercise the offline tests. The private dashboard smoke test skips when its manifest is absent.

For optional private briefings, copy [.env.example](.env.example) to `.env` and configure the chosen provider's API key and model. The app contacts the provider only when you select it and click **Generate AI Insights**. Review the aggregate context and provider terms before sending.

## Dataset, privacy and limitations

- **Data access** · Redistribution permission for the original workbook has not been established. Keep it, local databases, generated reports and credentials private. Even aggregate figures can expose information about small groups.
- **Demo scope** · The synthetic generator uses a fixed seed and simulated pricing assumptions. Demo results illustrate functionality and cannot validate performance on real transactions.
- **Interpretation** · Discount associations do not establish causation. Isolation Forest flags transactions for review. Business Health Index scores depend on the comparison group and weights.
- **Forecast horizon** · Four annual cycles and one holdout year limit generalization. The 2018 projections are historical estimates beyond the workbook's coverage.
