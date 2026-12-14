# RetailIQ · Statistical sales analytics and controlled AI insights

RetailIQ helps a retail analyst investigate why revenue growth can coexist with weak margins. Start with order-level returns and line-level losses, examine regional distributions and discount dependence, then compare the forecast and risk models against simple baselines.

**Original local study** · 9,994 order lines · 5,009 orders · 48 months · 29.50% lower holdout RMSE than seasonal naïve · 0.8434 loss-class F1 on the 2017 holdout.

[Learning guide and interview questions](docs/LEARNING_GUIDE.md) · [Mobile screenshot](docs/mobile.jpg)

![RetailIQ dashboard with fictional demonstration data](docs/overview.jpg)

The screenshot shows the independently generated 3,072-line synthetic demonstration. All analytical findings below refer to the original local workbook unless explicitly labeled synthetic.

## Architecture and stack

```mermaid
flowchart TD
    A[Locally supplied Excel] --> P[prepare.py]
    S[Seeded fictional generator] --> P
    P --> V[pandas validation and DuckDB initialization]
    V --> Q[Read-only SQL and filtered KPIs]
    Q --> T[SciPy tests and Statsmodels forecasts]
    Q --> M[scikit-learn and Optuna]
    Q --> B[Relative health index]
    P --> H[SHA-256 bundle manifest]
    H --> D[Streamlit dashboard]
    M --> D
    B --> D
    T --> D
    D --> F[Focus-specific aggregate facts]
    F --> R[Local rules or optional private SDK request]
    R --> C[Pydantic checks and local rendering]
```

Python 3.11, pandas, openpyxl, NumPy, DuckDB, SciPy, Statsmodels, scikit-learn, Optuna, Altair, Matplotlib, Seaborn and Streamlit power the analysis and UI. Pytest and AppTest exercise the code. The optional adapters use the Google GenAI and OpenAI SDKs, python-dotenv and Pydantic. Direct versions are pinned in requirements.txt.

## Quick start

Run from the repository root. Tested on Windows with Python 3.11.9. On Linux or macOS activate with `source .venv/bin/activate`.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pip check
python prepare.py --demo
streamlit run demo_app.py --server.address 127.0.0.1
```

If Windows pip cannot verify registry certificates, use `python -m pip install --use-feature=truststore -r requirements.txt` with a compatible pip. Open the printed local address. The demo needs no private input or keys. Its seed 713 generates fictional baskets, synthetic discounts and a simulated profit formula, so its model performance has no evidentiary value for real sales. The demo workspace is separate and Git-ignored.

### Reproduce the private analysis

Supply an authorized copy at `data/Retail-Supply-Chain-Sales-Dataset.xlsx`. Stop any active dashboard before replacing its snapshot. Run the demo and local entry points in separate processes.

```powershell
python prepare.py
python -m analysis.audit
python -m pytest -q
streamlit run streamlit_app.py --server.address 127.0.0.1
```

Preparation stages the existing Phase 1–3 commands in a temporary directory. It writes the database, validation and KPI report, statistical and forecast output, classification results, review tables, sensitivity analysis and 20 charts. The last file written is manifest.json. It records SHA-256 hashes of all required inputs and outputs and distinguishes synthetic from private data. Missing or changed files stop dashboard rendering with rebuild instructions. Hash checks are cached by file timestamps. They detect accidental mismatches, not malicious replacement of both files and manifest. Rebuild after analytical code changes or standalone CLI runs that overwrite bundle files. The public entry point bootstraps an absent synthetic workspace once per empty instance.

### Pages and data flow

The entry point streamlit_app.py owns navigation, scope and reset. dashboard/data.py uses the existing read-only DuckDB reader and bound filter lists. Streamlit caches deterministic queries by database timestamp and selection, and JSON artifacts by file timestamp. Credentials, SDK clients and external responses are excluded from shared caches. dashboard/pages.py renders these views.

| Page | Scope and purpose |
|---|---|
| Business Overview | Selected KPIs, sales and profit trends, regional and category comparisons, annual growth |
| Data Quality | Selected shipping counts alongside full-workbook validation. The manifest requires the original report. Rejected cells are displayed as counts only. |
| Statistical Analysis | Filtered correlations, distributions, order-level testing and corrected pairwise comparisons |
| Sales Forecasting | Filtered 2017 evaluation and historical 2018 projection, with diagnostics and a history check |
| ML Intelligence | Filtered Isolation Forest review at 1%, 2% or 5%, with identifiers omitted from the table. The second tab uses fixed full-history risk.json and PNGs. |
| Business Health Index | Filtered peer groups with default, equal and profit-focused weights, raw values and sensitivity |
| AI Insights | Explicit, session-local briefings with a sanitized preview and earlier-scope warning |

### Optional provider configuration

No API key is needed for rule-based mode. For external generation, choose a low-cost model enabled in your provider account that accepts JSON output. Copy .env.example to .env or .streamlit/secrets.toml.example to .streamlit/secrets.toml and populate only the provider you plan to use. Environment variables take precedence, then .env, then Streamlit secrets. Keep local files private. Never commit keys or paste them into a dashboard filter.

| Provider | Secret | Configured model identifier |
|---|---|---|
| Gemini | GEMINI_API_KEY | GEMINI_MODEL |
| OpenAI | OPENAI_API_KEY | OPENAI_MODEL |

Model names are intentionally blank. There is no automatic model lookup. analysis/llm_providers.py uses the Google GenAI generate_content or OpenAI Responses SDK when **Generate AI Insights** is clicked in the corresponding mode. A click can incur charges. Each generation is limited to one attempt, a 25-second SDK timeout and 700 output tokens. Temperature is set only for selected model families. Account access and model support are checked through the generation response. The first Gemini attempt fell back without a recorded cause. After the adapter update, one authorized free-tier generation with gemini-3.5-flash-lite and google-genai 3.9.0 succeeded using eight aggregate KPIs. Six metric references passed validation and the app rendered the figures locally. OpenAI remains mock-tested only.

For local troubleshooting, look for `failure_stage` in the Streamlit server log. Diagnostic codes distinguish configuration, client initialization, network or TLS, authentication, permission, model or endpoint availability, rate or quota limits, generation, JSON parsing, schema validation and metric-reference checks. These codes describe the observed stage. For example, a 429 alone cannot distinguish a temporary rate limit from exhausted quota. RetailIQ does not log request or response bodies, credentials or exception messages. The demo remains rule-based only.

analysis/ai_insights.py builds a context capped at 2,400 serialized characters. Choose Business overview, Statistical findings, Sales forecasting, Machine learning findings, Business health or Executive summary. Each projects selected aggregate facts, including correlations and regional test evidence, historical forecast evaluation and projected annual total, review counts, fixed classification scores, Optuna gain, five-seed stability and BHI peer scores and ranks under three weighting schemes. Fixed model evaluation ignores interactive filters. Empty selections mean all, null means unavailable. The prompt also contains fixed instructions and an action catalog. No transaction, customer, order ID, environment content or file path enters the analytical prompt. Aggregate values can still be confidential. Review the preview before sending them.

Providers select and prioritize metric and action IDs in a strict Pydantic plan. The app checks that every referenced fact is available, references match the selections and actions come from the approved catalog. It formats values, sentences and caveats locally instead of accepting unrestricted generated prose. This constrains unsupported numerical claims, but cannot guarantee that the prioritization is useful. A missing key or model, failed request, incompatible response, malformed JSON, unsupported claim or unknown identifier produces a labeled rule-based fallback. Exception text stays out of the UI. Changing filters never sends a request and an earlier briefing keeps its original scope.

### Phase 5 verification

The prepared private snapshot passed **69 tests in 62.03 s**. Tests cover all seven pages, six briefing focuses, offline SDK mocks, earlier scopes, stale artifacts, chronological isolation and synthetic input generation. The dashboard smoke test skips without a private manifest. Run `python -m pytest -q` after preparation for full coverage. Matplotlib box plots now use the orientation argument directly, eliminating the prior Seaborn deprecation warning.

Private preparation took 87.46 s and synthetic preparation 76.19 s locally. Private AppTest overview took 5.22 s initially and 0.12 s cached. A separate synthetic AppTest process measured 11.14 s initially, 0.17 s cached and a peak working set of about 183 MiB through overview rendering. These exclude browser and server startup. Peak preparation memory, concurrency and hosted performance remain unmeasured.

### Privacy and Community Cloud release checklist

The original workbook includes customer and sales staff names, customer and transaction identifiers, postal codes and geography. No redistribution grant was established. Removing names does not establish rights or prevent re-identification via small groups, unusual baskets or differencing across filters. Keep original and de-identified derivatives private pending rights and disclosure review. The relative scoring minimum of 30 orders is not a privacy guarantee. No workbook rows are sampled to create the demo.

1. Obtain approval for the synthetic-only configuration and review the Git diff, screenshots, published aggregate results and source license separately. Never include private workbooks, database snapshots, generated reports, review CSVs or secrets.
2. After publication is authorized, follow [Streamlit Community Cloud deployment instructions](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy). Select the approved repository and branch, `demo_app.py` entry point and Python 3.11 in Advanced settings. Leave provider secrets empty. The demo exposes local rules only.
3. Verify cold rebuild, memory, concurrent users, all seven pages and demo labels on the target host. A restart with empty storage triggers preparation again. If the host cannot finish preparation within its limits, stop and review a prebuilt synthetic-only bundle before release.
4. Keep external generation off publicly. Any later change requires authentication, rate and budget limits, server-side quotas and abuse monitoring. For local use review [Gemini pricing and data terms](https://ai.google.dev/gemini-api/docs/pricing) before sharing even aggregate facts.

No public deployment or source license is included.

## Original local study · Phase 1

## Data and architecture

- `analysis/data_loader.py` checks the normalized header set, converts dates, numeric measures and integer fields, and keeps postal codes as text. Rejected conversions become missing and are logged with the original value and Excel row. Numeric postal codes cannot recover any lost leading zeros.
- `analysis/validation.py` returns a dictionary of counts, types, conversion issues and date coverage. Duplicate counts are extra occurrences after normalization. Sales and integral quantities must be positive. Discounts must be in [0, 1].
- `app.py` runs the audit before calling `analysis/database.py` to rebuild orders and calendar in one transaction in `data/retailiq.duckdb`. Schema mismatches stop loading. Quality findings are advisory and do not remove lines. Review the audit before interpreting metrics on a new file.
- `analysis/kpis.py` opens the database read-only and binds lists to fixed SQL. Run the following after initialization.

```python
from analysis.kpis import reports

result = reports(regions=["West"], categories=["Technology"], years=[2016, 2017])
print(result["annual"])
```

Selections combine with AND across dimensions and OR within each list. Empty lists mean all. An unmatched selection returns zero counts and totals, null ratios and empty grouped results. Tests in `tests/test_phase1.py` use temporary workbooks and databases.

### Original sheet headers

**Retails Order Full Dataset** has 9,994 order lines and 23 columns.

Row ID, Order ID, Order Date, Ship Date, Ship Mode, Customer ID, Customer Name, Segment, Country, City, State, Postal Code, Region, Retail Sales People, Product ID, Category, Sub-Category, Product Name, Returned, Sales, Quantity, Discount, Profit

**Calendar Table** has 1,826 rows and 12 columns.

Date, Year, Quarter, Quarter (Q), Quarter & Year, Month, Month Name, Month & Year, Week of Year, Week of Year (W), Day of Week, Day Name

## Workbook audit

Both sheets have zero missing cells, rejected conversions and duplicate rows. There are no repeated row IDs, invalid sales, quantities or discounts, invalid dates, negative transit times, unknown return labels or conflicting order returns. All 1,826 calendar dates are unique and span 2014-01-01 through 2018-12-31. Every order and shipment matches exactly one date. Orders span 2014-01-02 through 2017-12-30 and shipments span 2014-01-15 through 2018-05-01. Reports derive periods directly from order dates.

Ship date minus order date exceeds seven days on 3,013 lines (30.15%). This agrees with the approximate 30% estimate. These warnings do not establish errors. Keep all lines and dates unchanged. Exclude unreliable shipping durations from future predictive features. The source does not establish why these intervals occur.

## KPI definitions and observed results

Revenue sums recorded sales, including returned lines. Profit sums recorded profit. No additional refund or discount is applied. Margin is total profit divided by revenue. Values below are rounded for display in source units. SQL uses floating point and retains unrounded measures.

- Revenue 2,297,200.86, profit 286,397.02 and margin 12.47%.
- 9,994 lines, 5,009 distinct orders and 793 distinct customers. Revenue per distinct order is 458.61.
- 800 lines marked Yes represent 296 distinct returned orders. Dividing by 5,009 orders gives 5.91%. The other label is Not.
- 1,871 lines have negative profit, or 18.72% of all lines.

Filters apply before aggregation. An order spanning categories can appear in multiple groups. Its filtered value includes only matching lines. Zero denominators produce null.

| Group | Lines | Revenue | Profit |
|---|---:|---:|---:|
| Central | 2,323 | 501,239.89 | 39,706.36 |
| East | 2,848 | 678,781.24 | 91,522.78 |
| South | 1,620 | 391,721.91 | 46,749.43 |
| West | 3,203 | 725,457.82 | 108,418.45 |
| Furniture | 2,121 | 741,999.80 | 18,451.27 |
| Office Supplies | 6,026 | 719,047.03 | 122,490.80 |
| Technology | 1,847 | 836,154.03 | 145,454.95 |

Monthly results sum sales and profit by observed order month. Annual growth divides the change in revenue by the preceding calendar year's revenue within the selection. Missing or zero prior revenue gives null. No adjustment is made for partial years.

| Year | Revenue | Growth |
|---|---:|---:|
| 2014 | 484,247.50 | unavailable |
| 2015 | 470,532.51 | −2.83% |
| 2016 | 609,205.60 | 29.47% |
| 2017 | 733,215.26 | 20.36% |

## Phase 2 — statistics and forecasting

Run Phase 1 once to initialize DuckDB. Then run the following from the repository root.

```powershell
.\.venv\Scripts\python app.py --phase2 > data/phase2.json
.\.venv\Scripts\python app.py --phase2 --regions West East --categories "Office Supplies" --years 2016 2017
```

The second example has too little history for forecasting. Statistics remain available. Both modules expose figures() separately from JSON results. The CLI saves eight PNGs for the full run under data/phase2. The JSON figures list identifies plots generated by that run. Filtered plots go in data/phase2/filtered. Tests in tests/test_phase2.py include changing holdout sales and checking that predictions stay fixed.

### Discount and line profit

Across 9,994 finite pairs at alpha 0.05, Pearson r = −0.21949 (p = 2.70e−109) measures weak negative linear association. Spearman rho = −0.54335 (p < 1e−300, returned as zero at machine precision) measures stronger negative monotonic association using ranks. Absolute coefficient cutoffs of 0.1, 0.3 and 0.5 label weak, moderate and strong associations as descriptive conventions. Extreme profits affect Pearson. Tied discounts, repeated orders and customers limit inference. Both two-sided p-values are exploratory. Product mix or pricing policy could contribute to the association. These results cannot predict the causal impact of a discount change.

### Regional order profit

All 5,009 orders mapped to one region each. Sum selected line profits per order. Stop on inconsistent regions or insufficient groups. Under the rank-test null, regional order-profit distributions are identical. The alternative is that at least two differ.

| Region | Orders | Mean | Median | SD | IQR | Skew | Shapiro W | p |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Central | 1175 | 33.79 | 6.98 | 426.48 | 61.44 | 8.94 | .3252 | 3.50e−54 |
| East | 1401 | 65.33 | 15.01 | 375.13 | 74.37 | −.41 | .3997 | 1.19e−55 |
| South | 822 | 56.87 | 17.46 | 312.32 | 74.65 | −.34 | .4769 | 1.17e−43 |
| West | 1611 | 67.30 | 23.80 | 254.56 | 71.01 | 10.73 | .3513 | 7.79e−60 |

Median-centered Levene F = 4.898, p = .002118. For groups passing Shapiro-Wilk, use ordinary ANOVA for comparable variances or Welch ANOVA after Levene rejection. Both test equal means and report descriptive eta squared. The conservative rank fallback triggers on any Shapiro rejection. Large samples can flag trivial deviations, but here all W values are below .48 and the skew and dispersion vary considerably. Repeated customers may violate independence even after aggregation.

Kruskal-Wallis H(3) = 146.5802, p = 1.44e−31. Reject identical distributions at .05. Rank epsilon squared H/(N−1) = .02927 indicates modest separation. Differing shapes prevent a simple interpretation as a test of medians or means. Central warrants investigation, ideally accounting for product mix before changing policy.

After omnibus rejection, two-sided Mann-Whitney U comparisons use Holm step-down adjustment to control family-wise error across six pairs. Adjusted p-values are Central–East 1.02e−9, Central–South 9.74e−13, Central–West 9.55e−33, East–South .1008, East–West 1.82e−7 and South–West .003968. Only East–South lacks evidence at .05. For ANOVA branches, the analogous comparisons use pooled or Welch two-sample t tests with Holm correction.

### Historical evaluation

DuckDB summed sales by order month. All 48 months were consecutive, unique and finite. Gaps stop forecasting without imputation. Training used January 2014 through December 2016. January through December 2017 was held out. Seasonal naive repeats the trailing 12 months. With only three training cycles, we fixed an additive trend and additive annual seasonal component in advance to allow growth and absolute monthly deviations without estimating proportional effects or searching configurations. Statsmodels optimized smoothing and initial states on scaled training values alone.

| Model | MAE | RMSE | MAPE |
|---|---:|---:|---:|
| Seasonal naive | 18,031.99 | 20,424.97 | 28.85% |
| Holt-Winters | 13,257.39 | 14,398.64 | 21.74% |

MAPE used all 12 nonzero actuals. Holt-Winters lowered RMSE by 29.50%. The lower RMSE wins, with ties going to seasonal naive. A single test year used for selection cannot establish performance in other years.

Training residuals averaged −0.02 with sample SD 8,432.67. ACF was .0065 at lag 1, −.3296 at lag 7 and −.2668 at lag 12. Ljung-Box used floor(36/5) = 7 lags and deducted three smoothing coefficients as an approximate degrees-of-freedom adjustment. Q(4) = 7.4512, p = .1139. No significant joint evidence through lag 7, though lag 7 merits monitoring. Estimated initial states and the short history limit calibration. This test does not cover annual dependence or establish model correctness.

### Forecast beyond the workbook

Refitting Holt-Winters on all 48 months yielded January–December 2018 point forecasts totaling 795,688.23 in source units. These are historical projections beyond the dataset. There are no 2018 sales observations for validation. For each month the approximate 95% prediction interval uses the 2.5th and 97.5th percentiles across 10,000 simulated paths, seed 42. Statsmodels propagates resampled centered full-fit residuals through the additive model. If seasonal naive wins, each horizon within the next year uses a resampled centered year-over-year error added to last year's month.

These intervals describe individual future observations conditional on the fit. They are neither parameter confidence intervals nor a simultaneous annual band. Four annual cycles provide few residuals. Dependence, changing variance, changing demand and omitted parameter or selection uncertainty can make the intervals too narrow. Avoid using them as guaranteed inventory limits.

### Simulation check during Phase 3

The saved widths ranged from 31,229.1454 to 31,229.1509. Full-history level and trend smoothing were 1.4901e−8 and 1.4779e−8, with seasonal smoothing zero. In scaled units a zero-shock path matched the point forecast within 9e−16. A single unit shock changed the current simulated observation by 1 and the next by 2.968e−8. The fitted states barely respond, so each horizon gets almost all its uncertainty from that month's innovation. The residual simulation is working. It still conditions on estimated parameters. A regression test checks propagation separately on synthetic data.

## Phase 3 — review, loss risk and business health

After installing requirements and initializing the Phase 1 snapshot, run from PowerShell.

```powershell
.\.venv\Scripts\python app.py --phase3
.\.venv\Scripts\python app.py --phase3 --years 2016 2017
.\.venv\Scripts\python -m pytest -q
```

The first command fits the full study and writes data/phase3/results.json, risk.json, 12 PNGs and three CSVs (review, models, sensitivity). The second illustrates filtering. Region, category and year filters recompute isolation and health only under data/phase3/filtered. Classification is skipped, keeping evaluation tied to the full snapshot. Use the current JSON figures list to identify available charts. Reruns overwrite same-name outputs. Generated data stays local.

### Historical review

analysis/anomaly_detection.py fits 100 Isolation Forest trees with seed 42, automatic subsampling and contamination .02 to sales, profit, quantity and discount. Shipping durations are excluded. Scores negate score_samples so higher means more isolated. Among 9,994 complete lines, 200 (2.0012%) were unusual transactions for review. The top line, row 9040, had profit 4,946.37. The review quota is chosen in advance and ties can affect the count. There are no independent anomaly labels for estimating prevalence or tuning with Optuna. Filtered scores depend on the comparison population. Incomplete rows and constant fields are omitted. Fewer than 50 complete lines or no varying fields produces a warning.

### Loss classification

analysis/profit_risk.py predicts class 1 for strictly negative line profit. The decision point follows selection of quantity, discount and ship mode. Category, sub-category, region, customer segment and order month are also known. Recorded sales are excluded because their availability before final pricing was not verified. The allowlist excludes profit-derived fields, returns, fulfillment outcomes, IDs and personal information. Order IDs check group boundaries. There are 1,871 losses and 8,123 other lines. Majority accuracy alone hides missed losses.

All 2014–2016 lines (6,682 lines, 3,322 orders, 1,251 losses) form development data. Train on 2014 to validate 2015, then 2014–15 to validate 2016. Each boundary has zero shared orders. Each pipeline fits numeric standardization and categorical one-hot encoding on training rows only, ignoring unknown levels at prediction. The 2017 evaluation contains 3,312 lines from 1,687 orders including 620 losses. Repeated customers may still induce dependence.

Optuna TPE with seed 42 maximized mean positive-class F1, balancing precision and recall when error costs are unknown. The 15 trials took 30.02 seconds in the final local build. Best settings were 100 trees, depth 17, minimum split 6, minimum leaf 7, all features per split (1.0), no class weights. Validation F1 rose from .82186 to .84520. The two optimized folds scored .84759 and .84281. This selection score may be optimistic after search. No threshold tuning or model switching used 2017.

| Model | CV F1 | 2017 accuracy | Precision | Recall | F1 | ROC-AUC | Average precision |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority | .0000 | .8128 | 0 | 0 | 0 | .5000 | .1872 |
| Logistic | .8321 | .9463 | .9170 | .7839 | .8452 | .9851 | .9467 |
| Default forest | .8219 | .9423 | .8950 | .7839 | .8358 | .9732 | .9230 |
| Optimized forest | .8452 | .9450 | .9041 | .7903 | .8434 | .9843 | .9448 |

Logistic regression scored slightly higher on holdout F1. The validation-selected forest at seed 42 caught 490 losses, missed 130 and raised 52 false alarms. Across seeds 42, 123, 202, 456 and 789 the respective F1 scores were .84337, .84582, .84522, .84781 and .85000. ROC-AUC values were .98430, .98405, .98417, .98399 and .98395. Mean ± population SD was .84644 ± .00227 for F1 and .98409 ± .00013 for ROC-AUC. Variation was small on the fixed split. Future distribution changes remain untested.

Discount accounted for 83.36% of optimized forest impurity reduction. The logistic coefficient was +5.245 per training SD of discount on the log-odds scale. Importance can favor features with more split points and correlated predictors can share credit. One-hot coefficients depend on coding and regularization. Neither estimate justifies a causal pricing claim.

### Business Health Index

analysis/health_index.py uses the latest year with all 12 order months (2017) against the immediate preceding complete year (2016). Each peer needs all months and at least 30 distinct orders in both years, an illustrative stability threshold. Month presence cannot establish that every day was recorded. Missing periods, undefined ratios and ineligible groups generate warnings without scoring missing values as zero.

For each dimension independently, min-max scale each raw measure across eligible peers to 0–100. Profit margin (sum profit / sum sales) and sales growth (current / prior sales − 1) increase with raw value. Negative margins remain eligible. Reverse the scale for line-average discount and distinct returned orders / distinct orders. This discount measure rewards lower discounting without measuring incremental sales. A constant component scores 50 for everyone with a warning. Filters can alter both the raw measures and the reference group.

Default BHI = 0.40 × profitability + 0.20 × discount efficiency + 0.20 × return performance + 0.20 × growth. Alternatives use 25% each or 55%, 15%, 15%, 15%. Ranks share the minimum position on ties.

| Peer | Default | Equal | Profit-focused |
|---|---:|---:|---:|
| West | 80.00 | 75.00 | 85.00 |
| East | 77.22 | 75.41 | 79.04 |
| South | 57.95 | 68.26 | 47.63 |
| Central | 17.28 | 21.60 | 12.96 |
| Office Supplies | 79.15 | 77.57 | 80.73 |
| Technology | 77.05 | 71.31 | 82.79 |
| Furniture | 0.00 | 0.00 | 0.00 |

Equal weights put East ahead of West. Profit-focused weights put Technology ahead of Office Supplies. Furniture ranks last on all four measures despite its positive margin. Small peer sets amplify extremes. The weights are illustrative, and this relative score has no calibrated interpretation as business failure probability.


## Phase 5 · independent checks

Run `python -m analysis.audit` after private preparation. Eleven KPI formulas matched pandas for the full sample and each category. Filtering yielded partial baskets in 1,127 Furniture orders, 1,559 Office Supplies orders and 1,072 Technology orders. These counts overlap.

The following comparison holds the optimized forest settings, seed 42 and preprocessing design fixed. Only the available predictors change. No new search or 2017 evaluation was used.

| Predictors | Validate 2015 | Validate 2016 | Mean loss F1 |
|---|---:|---:|---:|
| All eight | .84759 | .84281 | .84520 |
| Discount only | .82319 | .83095 | .82707 |
| Excluding discount | .49544 | .48900 | .49222 |

Removing discount costs .35298 mean F1, while discount alone comes within .01813 of the full model. The same folds informed the original tuning, so these are diagnostic comparisons. Verify that the final offered discount is known before scoring and monitor policy changes. This experiment cannot establish pricing causality or measure future performance.
