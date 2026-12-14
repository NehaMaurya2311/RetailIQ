# RetailIQ learning guide

Read the modules in the order below. Trace one quantity from workbook to dashboard before reading the model code. The examples refer to the original private study. If you have only the synthetic demo, reproduce the method and expect different numbers.

## Phase 1 · Build a trustworthy denominator

### Workbook validation

**Problem.** A sale can span several lines, and suspicious shipment dates might distort a model. In `analysis/data_loader.py`, follow `load_excel` from the two named sheets through header normalization and typed conversion. Rejected conversions retain their Excel row and source value in the private audit. `analysis/validation.py` consumes both frames and produces counts, ranges, warnings and calendar coverage. It checks each date against a unique calendar key. A calendar containing duplicate dates could multiply sales in a join.

The audit found 9,994 lines, 5,009 orders and 793 customers. All 1,826 calendar dates were unique and every order and ship date matched. Yet 3,013 shipping intervals exceeded seven days (30.15%). A valid date is not necessarily a reliable duration. Deleting these rows would remove nearly a third of the sample. Guessing a date format could introduce new errors. We kept the records and excluded duration from predictors. Numeric postal codes read as text cannot restore missing leading zeros.

**Interview question. Why preserve suspect rows?** The warning concerns one measurement. Removing entire sales changes every downstream denominator and could bias regional comparisons. Check the source system before proposing a correction.

### DuckDB and KPI grain

Read `analysis/database.py` and `analysis/kpis.py`. Initialization replaces both tables within a transaction. Analysis uses independent read-only connections. The selected CTE binds lists rather than interpolating text. OR applies within a list and AND applies across dimensions. Empty lists mean all. DuckDB gives the CLI and UI one definition of each business metric without a separate server. A pandas-only approach would work at this scale and serves as the independent audit in `analysis/audit.py`.

Profit margin is sum(profit)/sum(sales), a revenue-weighted measure. Averaging line margins would give every small line the same influence as a large one. There are 800 returned lines but 296 returned orders. Dividing 296 by 5,009 gives 5.91%. The loss share uses 1,871/9,994 = 18.72%. SQL NULLIF handles a missing denominator. A self-join to year minus one prevents 2017 being compared with 2015 if 2016 is filtered out.

**Exercise.** Run `python -m analysis.audit`. It checks eleven metrics for the full sample and each category. Furniture includes 1,127 partial orders. Compare a filtered basket's sum with the sum across all its items.

**Interview question. Can category order counts be added?** An order can appear once in more than one category. Aggregate distinct IDs from the desired population. Category AOV includes only selected lines.

## Phase 2 · Separate evidence from interpretation

### Correlations and regional tests

`analysis/statistical_analysis.py` converts finite discount and profit pairs into coefficients and exploratory p-values. Pearson divides covariance by the two standard deviations. Spearman applies the same idea to ranks. The observed −.2195 and −.5434 show that rank association was stronger. Extreme profits can affect Pearson and tied discounts constrain ranks. Constant input makes a coefficient undefined. A numerical zero returned for a very small p-value is labeled below numerical precision. Lines share orders and customers. Pricing policy and product mix could influence both measures.

Regional testing moves from lines to summed profits per order after checking the order belongs to one region. Four groups of 822–1,611 orders passed the minimum size rule. Shapiro-Wilk checks compatibility with normality. Median-centered Levene compares absolute deviations from group medians. Its p-value was .00212. Under approximate normality, use ordinary ANOVA for similar variances or Welch for unequal variance. The implementation conservatively chooses ranks after any Shapiro rejection. Large samples can overreact to small departures. Here all W statistics were below .48 and the shapes varied considerably.

Kruskal-Wallis compares pooled ranks under a null of identical distributions. H = 146.58 with three degrees of freedom, p = 1.44e−31. Rank epsilon squared = H/(N−1) = .02927. Large statistical evidence coexists with modest practical separation. Different shapes preclude a clean median interpretation. Independent orders remain an approximation because customers repeat.

**Interview question. Why Holm?** Six unadjusted comparisons increase the chance of a false discovery. Holm orders p-values and compares the smallest against alpha/6, then alpha/5 and so on until a failure. Two-sided Mann-Whitney tests left East vs South inconclusive (adjusted p = .1008). A clustered bootstrap by customer could address dependence in future work.

### Forecasting

`analysis/forecasting.py` takes the ordered DuckDB monthly series. A missing month could be missing data, so the validator refuses to fill it with zero. Use January 2014–December 2016 for training and 2017 for evaluation. The baseline repeats the last 12 months. Additive Holt-Winters estimates level, trend and a repeating monthly effect. Conceptually a forecast adds level, horizon times trend and the seasonal term. Scaling training values improved numerical conditioning. A multiplicative model would assume proportional seasonal swings. Three training cycles offer little evidence for choosing among many configurations.

Compare errors on identical dates. MAE averages absolute misses. RMSE takes the square root of mean squared errors and penalizes large misses more. MAPE divides absolute errors by nonzero actuals. All 12 months contributed. Seasonal naïve MAE/RMSE/MAPE were 18,031.99 / 20,424.97 / 28.85%. Holt-Winters achieved 13,257.39 / 14,398.64 / 21.74%. Relative RMSE reduction = 1 − 14,398.64/20,424.97 = 29.50%. The evaluation year chose the winner and therefore is not an independent second test of selection.

The training residual mean was −.02, SD 8,432.67. Lag-seven autocorrelation was −.330. Ljung-Box Q = 7.45 at seven lags, approximate adjusted p = .114. This does not rule out annual dependence. The refit used 48 observations and simulated 10,000 paths with seed 42 using centered residuals. Pointwise 2.5% and 97.5% quantiles describe monthly observations conditional on the fit. They omit parameter uncertainty, serially correlated shocks and model selection. The projected total 795,688.23 is for historical 2018.

**Interview question. Why were interval widths almost constant?** Smoothing estimates approached zero. A one-unit innovation changed the next simulated point by only 2.97e−8. The zero-shock path reproduced the point forecast. See `test_forecast_impulse` in `tests/test_phase3.py` and the holdout perturbation in `tests/test_phase2.py`. A parameter bootstrap would answer a broader uncertainty question.

## Phase 3 · Review transactions and predict losses

### Isolation Forest

`analysis/anomaly_detection.py` uses historical sales, profit, quantity and discount. Random splits tend to isolate sparse observations in fewer steps. We negate score_samples so larger scores are easier to interpret as more unusual. The output includes a threshold, scores and a ranked review list. With 100 trees and seed 42, .02 contamination flagged 200 lines. The highest-scoring line had positive profit. A univariate threshold could miss unusual combinations. There were no trusted labels for tuning. Fewer than 50 complete lines or no varying fields produces a warning.

**Interview question. Did the model discover a 2% incident rate?** No. The review budget was specified in advance. Changing the population or threshold changes membership. Investigate unusual lines before assigning a cause.

### Feature availability, preprocessing and validation

In `analysis/profit_risk.py`, read `features`, `target`, `split` and `pipeline` together. The target equals one when profit is negative. Historical profit can support transaction review but would reveal the classification label. Only offered discount, quantity, category, sub-category, region, segment, selected ship mode and order month enter the pipeline. The business assumption is that all eight are known at scoring time. Sales availability was uncertain. Exclude customer fields, order identifiers, returns and delivery outcomes.

StandardScaler subtracts the training mean and divides by training SD. This matters for regularized logistic regression. Trees generally need no scaling but sharing the transformer keeps the inputs comparable. OneHotEncoder gives category indicators without imposing an order and handles unseen categories. Fit the ColumnTransformer on each training fold. Fitting once on the entire frame would expose future distributions. The tests insert a new category and extreme quantities into the holdout and check the encoder and scaler.

Train 2014 → validate 2015, then train through 2015 → validate 2016. Every boundary checks order disjointness. Fit the chosen configuration on 6,682 lines and test on 3,312 lines in 2017. There were 620 losses. Random row splitting could put related lines on both sides. A group-only random split would still mix time periods. Repeat customers remain possible across years.

**Interview question. Why use a dummy model?** Predicting the majority class gets 81.28% accuracy but no true positive losses. F1 = 2TP/(2TP+FP+FN) balances precision and recall when the monetary costs have not been specified. It ignores true negatives and transaction size, so a cost-based threshold may be preferable when costs are available.

### Optuna, interpretation and stability

Optuna TPE explored 15 forests with seed 42. Each trial scored the same two expanding folds. The best forest used 100 trees, depth 17, minimum split 6, minimum leaf 7, all features and no class weighting. Mean validation F1 rose from .82186 to .84520. More trials on only two folds could increase selection bias. A small grid search is another reproducible choice.

The selected forest caught 490 losses, missed 130 and raised 52 false positives. F1 = .84337 and ROC-AUC = .98430. Logistic regression had slightly higher holdout F1 (.84522) but lower validation F1 (.83206). Changing the winner after seeing 2017 would reuse the test set. The logistic discount coefficient was +5.245 per training SD on the log-odds scale. The forest attributed 83.36% of impurity reduction to discount. This measure can favor predictors with many useful split points.

Across 42, 123, 202, 456 and 789 the fixed forest's mean F1 was .84644 with population SD .00227. Mean ROC-AUC was .98409 with SD .00013. Holding the evaluation rows fixed isolates model randomness. Rolling evaluation across later periods would be needed to assess drift.

**Interview question. Does high ROC-AUC prove leakage?** No. Inspect availability, grouped splits and the preprocessing fit, then remove suspected signals. Phase 5 found discount alone almost matched the full specification. That calls for checking when discount becomes final, especially if a pricing policy changes.

### Business Health Index

`analysis/health_index.py` maps two complete consecutive years into peer scores. It requires monthly coverage and 30 orders per peer in each year. For profit margin and growth, use 100 × (value − peer minimum)/(peer maximum − peer minimum). Reverse the result for line-average discount and unique-order return rate. Constant components receive 50 with a warning. Missing components prevent scoring. Negative margins remain meaningful. Absolute benchmarks would be more stable across filters if credible benchmarks were available.

Weight profitability at 40% and the other three at 20% each. West scored 80 and East 77.22. Equal weights reversed them. Office Supplies led at 79.15. Raising profitability to 55% moved Technology into first place. The weights reflect priorities and do not represent a calibrated failure probability.

**Interview question. How can Furniture score zero with positive profit?** Its 1.40% margin was lowest among the three categories and it also ranked last on the remaining components. Every scaled contribution was zero. Changing peers changes that interpretation.

## Phase 4 · Make results inspectable

### Streamlit

`streamlit_app.py` collects region, category and year filters. `dashboard/data.py` caches deterministic aggregates by version and selection. `dashboard/pages.py` distinguishes filtered review counts from fixed 2017 model evaluation. The UI reads saved classification results so navigating never runs Optuna. The final private AppTest overview took 5.22 s on first render and .12 s cached. Browser and server startup are separate costs.

**Interview question. What can go wrong with caching?** An insufficient key can reuse a result for the wrong filters. Session-local briefings keep a copy of the original facts, focus and version and show an earlier-scope warning. Missing files stop rendering. In AppTest the relative script path resolved under tests, so the test uses an absolute path derived at runtime. Widget selection uses labels to avoid confusing sidebar navigation with page controls.

### Controlled explanations

`analysis/ai_insights.py` turns computed values into an allowlisted dictionary. `analysis/llm_providers.py` calls an SDK only on explicit generation. The optional model selects IDs and priorities. Pydantic rejects extra fields and checks shape. The renderer verifies the exact reference set, available values and approved actions before generating any displayed number. Invalid prose, invented amounts, unknown metrics, timeout and missing credentials all lead to local rules. There is no text-to-SQL interface.

**Interview question. Why not validate arbitrary prose with a schema?** Well-formed JSON can contain unsupported claims. Restricting identifiers and formatting values locally closes that route but cannot guarantee sensible prioritization. The first authorized Gemini attempt fell back without a recorded cause. A later authorized free-tier check succeeded with gemini-3.5-flash-lite after adding a per-focus JSON schema, verified TLS contexts and explicit candidate checks. The original cause remains unknown. See tests/test_gemini.py for offline tests that exercise the real SDK serializer and parser by intercepting the HTTP transport. No live OpenAI request was performed. Both mocked success paths passed.

## Phase 5 · Reproduce and challenge the project

### Dependence experiment

`analysis/audit.py` fixes the original tuned parameters and varies the ColumnTransformer inputs. All-feature F1 scores were .84759/.84281, discount-only .82319/.83095 and no-discount .49544/.48900. Mean F1 fell by .35298 without discount. This is evidence of dependence under this configuration. The reduced-feature models were not reoptimized and the original folds informed tuning. No holdout data informed the comparison. A future pricing intervention would require a different causal design.

### Artifact integrity and public demonstration

`prepare.py` stages the CLI steps and writes a manifest last. `analysis/artifacts.py` streams hashes and checks every required file. The original input and outputs live in data. The synthetic path uses a seeded fictional process in demo_workspace/data. The latter never reads original rows. It models artificial margins, so it can test software behavior but cannot validate business conclusions. Demo mode disables external providers.

**Interview question. What does the fingerprint guarantee?** It detects byte changes relative to the manifest. It cannot authenticate an attacker-controlled manifest or detect an analytical code change by itself. Rebuild deliberately when code changes. The test suite mutates an input, removes an output and swaps source mode to exercise these boundaries.

**Release exercise.** Follow the README in a separate workspace. Run the demo, narrow the years until forecasting becomes unavailable, compare the two BHI leaders under alternative weights, then inspect the ML briefing. Confirm only the review metrics follow filters. Before sharing anything review the Git file list and secrets exclusions. Small groups can reveal information even without names, and de-identification alone cannot grant redistribution rights.
