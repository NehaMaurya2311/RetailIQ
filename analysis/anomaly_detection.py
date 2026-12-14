"""Historical order-line review, independent of supervised learning."""
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

FIELDS = ["sales", "profit", "quantity", "discount"]


def detect(lines: pd.DataFrame, contamination: float = .02) -> dict:
    """Use negative score_samples so unusually isolated lines score higher."""
    params = dict(n_estimators=100, contamination=contamination, random_state=42, max_samples="auto")
    data = lines.dropna(subset=FIELDS)
    data = data[np.isfinite(data[FIELDS]).all(axis=1)]
    fields = [c for c in FIELDS if data[c].nunique() > 1]
    result = dict(n=len(data), excluded=len(lines)-len(data), features=fields, params=params,
                  warnings=[], scores=[], flagged=[],
                  interpretation="Unusual transactions for review. Higher scores indicate greater isolation.",
                  limitations="Contamination sets a review quota, not an observed anomaly rate. No labels for tuning.")
    if len(data) != len(lines):
        result["warnings"].append("Excluded incomplete or non-finite lines.")
    if len(data) < 50 or not fields:
        result["warnings"].append("Need at least 50 complete lines and a varying feature.")
        return result
    model = IsolationForest(**params).fit(data[fields])
    scored = data.assign(score=-model.score_samples(data[fields]))
    flagged = scored[scored.score > -model.offset_].sort_values("score", ascending=False)
    details = ["row_id", "order_id", "region", "category"] + FIELDS + ["score"]
    result.update(count=len(flagged), pct=100*len(flagged)/len(data), threshold=float(-model.offset_),
                  scores=scored[["row_id", "score"]].to_dict("records"),
                  flagged=flagged[details].to_dict("records"))
    return result


def figures(lines: pd.DataFrame, result: dict) -> dict:
    """Highlight only scored observations."""
    from matplotlib.figure import Figure
    if not result["scores"]:
        return {}
    data = lines.merge(pd.DataFrame(result["scores"]), on="row_id")
    plots = {k: Figure(figsize=(9, 5), layout="constrained") for k in ["transactions", "isolation"]}
    ax = plots["transactions"].subplots()
    for flag, g in data.groupby(data.score > result["threshold"]):
        ax.scatter(g.sales, g.profit, s=18 if flag else 7, alpha=.75 if flag else .3,
                   label="Unusual transactions for review" if flag else "Other lines")
    ax.set(xlabel="Sales", ylabel="Profit", title="Historical order lines")
    ax.legend()
    ax = plots["isolation"].subplots()
    ax.hist(data.score, bins=50)
    ax.axvline(result["threshold"], color="darkorange", label="Review threshold")
    ax.set(title="Isolation Forest scores", xlabel="Isolation score", ylabel="Lines")
    ax.legend()
    return plots
