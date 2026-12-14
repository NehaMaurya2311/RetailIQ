"""Monthly evaluation and one-year predictive simulation."""
import warnings

import numpy as np
import pandas as pd
from statsmodels.tsa.holtwinters import ExponentialSmoothing
from statsmodels.tsa.stattools import acf
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tools.sm_exceptions import ConvergenceWarning


def monthly(rows: list[dict]) -> pd.Series:
    """Validate the monthly DuckDB report without imputing gaps."""
    if not rows:
        raise ValueError("No monthly sales.")
    index = pd.PeriodIndex([r["period"] for r in rows], freq="M")
    if index.hasnans or not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError("Invalid, duplicate or unordered months.")
    if not index.equals(pd.period_range(index[0], index[-1], freq="M")):
        raise ValueError("Missing months. No sales imputed.")
    values = np.array([r["revenue"] for r in rows], dtype=float)
    if not np.isfinite(values).all():
        raise ValueError("Non-finite monthly sales.")
    if len(index) < 48:
        raise ValueError("Need 48 consecutive months for 36 training and 12 holdout months.")
    return pd.Series(values, index=index)


def seasonal_naive(values: np.ndarray) -> np.ndarray:
    """Repeat the latest complete seasonal cycle."""
    return values[-12:].copy()


def metrics(actual: np.ndarray, predicted: np.ndarray) -> dict:
    """Calculate percentage errors only on nonzero months."""
    error = actual - predicted
    mask = actual != 0
    return dict(mae=float(np.mean(abs(error))), rmse=float(np.sqrt(np.mean(error**2))),
                mape_pct=float(100*np.mean(abs(error[mask]/actual[mask]))) if mask.any() else None,
                mape_n=int(mask.sum()))


def fit_hw(y: np.ndarray):
    """Scale for optimization. Use a fixed additive specification."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return ExponentialSmoothing(y, trend="add", seasonal="add", seasonal_periods=12,
                                    initialization_method="estimated").fit(optimized=True)


def diagnostics(residuals: np.ndarray) -> dict:
    """Check training errors at n/5 lags, capped at one season."""
    lag = min(12, len(residuals)//5)
    result = dict(mean=float(residuals.mean()), sd=float(residuals.std(ddof=1)),
                  residuals=residuals.tolist(), lag=lag)
    if np.ptp(residuals) < 1e-9:
        return dict(result, acf=[], interpretation="Near-constant errors. Diagnostics undefined.")
    lb = acorr_ljungbox(residuals, lags=[lag], model_df=3, return_df=True).iloc[0]
    return dict(result, acf=acf(residuals, nlags=12, fft=False).tolist(),
                q=float(lb.lb_stat), p=float(lb.lb_pvalue),
                interpretation=("Possible remaining serial structure." if lb.lb_pvalue < .05 else
                                "No significant serial dependence detected at tested lags. This does not validate the model."))


def forecast(rows: list[dict]) -> dict:
    """Compare holdout errors before refitting only the winning method."""
    out = dict(n=len(rows), warnings=[], season=12,
               methods={"naive": "Seasonal naive", "hw": "Additive Holt-Winters"},
               assumptions="Additive trend and seasonality allow absolute changes without proportional scaling. "
               "Prediction simulations assume exchangeable centered additive errors.",
               limitations="Few annual cycles and one holdout. Conditional pointwise intervals omit parameter "
               "and model-selection uncertainty and may include negative sales.")
    try:
        series = monthly(rows)
        y = series.to_numpy()
        train, test = y[:-12], y[-12:]
        if not np.ptp(train):
            raise ValueError("Constant training history cannot support seasonal estimation.")
        scale = np.std(train)
        model = fit_hw(train / scale)
        predictions = dict(naive=seasonal_naive(train), hw=model.forecast(12)*scale)
        scores = {key: metrics(test, pred) for key, pred in predictions.items()}
        base, hw = scores["naive"]["rmse"], scores["hw"]["rmse"]
        selected = "hw" if hw < base else "naive"
        out.update(periods=series.index.astype(str).tolist(), actual=y.tolist(),
                   training_range=[str(series.index[0]), str(series.index[-13])],
                   holdout_range=[str(series.index[-12]), str(series.index[-1])],
                   train_n=len(train), holdout=dict(n=12, metrics=scores,
                   predictions={k: v.tolist() for k, v in predictions.items()},
                   improvement_pct=100*(base-hw)/base if base else None),
                   selected=selected, rationale="Lowest holdout RMSE, seasonal naive wins ties.",
                   diagnostics=diagnostics(model.resid*scale))
        rng = np.random.default_rng(42)
        if selected == "hw":
            scale = np.std(y)
            full = fit_hw(y / scale)
            point = full.forecast(12)*scale
            errors = full.resid
        else:
            point = seasonal_naive(y)
            errors = y[12:] - y[:-12]
        shocks = rng.choice(errors-errors.mean(), size=(12, 10000))
        if selected == "hw":
            paths = full.simulate(12, repetitions=10000, error="add", random_errors=shocks)*scale
        else:
            paths = point[:, None] + shocks
        low, high = np.quantile(paths, [.025, .975], axis=1)
        if not np.isfinite([low, high, point]).all():
            raise ValueError("Forecast produced non-finite results.")
        out["future"] = dict(periods=pd.period_range(series.index[-1]+1, periods=12, freq="M").astype(str).tolist(),
                             point=point.tolist(), lower=low.tolist(), upper=high.tolist(),
                             method="95% pointwise residual bootstrap, 10000 paths, seed 42")
    except (ValueError, ConvergenceWarning, FloatingPointError, np.linalg.LinAlgError) as exc:
        out["warnings"].append(str(exc))
    return out


def figures(result: dict) -> dict:
    """Separate historical evaluation and future predictions on a shared timeline."""
    from matplotlib.figure import Figure
    if "future" not in result:
        return {}
    plots = {name: Figure(figsize=(11, 5), layout="constrained")
             for name in ("sales", "residuals", "errors", "acf")}
    d = result["diagnostics"]
    dates = pd.to_datetime(result["periods"])
    ax = plots["sales"].subplots()
    ax.plot(dates, result["actual"], label="Observed", color="#203750")
    for key, label in [("naive", "Seasonal naive"), ("hw", "Holt-Winters")]:
        ax.plot(dates[-12:], result["holdout"]["predictions"][key], "--", label=label+" holdout")
    future = result["future"]
    t = pd.to_datetime(future["periods"])
    ax.plot(t, future["point"], color="teal", label="Future forecast")
    ax.fill_between(t, future["lower"], future["upper"], alpha=.18, color="teal", label="95% prediction interval")
    ax.set(title="Monthly sales  |  Historical comparison and next 12 months", ylabel="Sales")
    ax.legend(fontsize=8)
    ax = plots["residuals"].subplots()
    ax.plot(dates[:-12], d["residuals"])
    ax.axhline(0, color="gray", ls="--")
    ax.set_title("Holt-Winters training residuals")
    ax = plots["errors"].subplots()
    ax.hist(d["residuals"], bins="auto")
    ax.set(title="Training error distribution", xlabel="Residual", ylabel="Months")
    ax = plots["acf"].subplots()
    if d["acf"]:
        ax.stem(range(1, 13), d["acf"][1:])
        bound = 1.96 / np.sqrt(result["train_n"])
        ax.axhspan(-bound, bound, alpha=.1)
    ax.set(title="Residual autocorrelation", xlabel="Lag in months", ylabel="ACF")
    return plots
