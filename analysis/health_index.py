"""Peer-relative annual business indicators."""
import numpy as np
import pandas as pd

COMPONENTS = ["margin", "discount", "returns", "growth"]
WEIGHTS = {"default": [.4, .2, .2, .2], "equal": [.25]*4, "profit": [.55, .15, .15, .15]}


def normalize(values: pd.Series, inverse: bool = False) -> pd.Series:
    """Map tied peers to neutral 50, preserving unavailable scores."""
    span = values.max() - values.min()
    scores = (values - values.min()) / span * 100 if span else values*0 + 50
    return 100 - scores if inverse else scores


def index(df: pd.DataFrame, dimension: str, minimum: int = 30) -> dict:
    """Compare the latest full year against its immediate predecessor."""
    out = dict(dimension=dimension, warnings=[], groups={}, minimum_orders=minimum,
               weights={k: dict(zip(COMPONENTS, v)) for k, v in WEIGHTS.items()})
    years = df.order_date.dt.year
    months = df.order_date.dt.month.groupby(years).nunique()
    complete = months[months == 12].index
    if not len(complete) or max(complete)-1 not in complete:
        out["warnings"].append("Two consecutive complete years required.")
        return out
    year = int(max(complete))
    out.update(year=year, previous=year-1)
    if year < years.max():
        out["warnings"].append("Incomplete latest year excluded.")
    peers = {}
    for key, group in df.groupby(dimension):
        a = group[group.order_date.dt.year == year-1]
        b = group[group.order_date.dt.year == year]
        if any(g.order_id.nunique() < minimum or g.order_date.dt.month.nunique() != 12
               for g in [a, b]):
            out["warnings"].append(f"{key}: need 12 months and {minimum} orders in each year.")
            continue
        if (not np.isfinite(a.sales).all() or not np.isfinite(b[["sales","profit","discount"]]).all().all()
                or min(a.sales.sum(), b.sales.sum()) <= 0 or not b.returned.isin(["Yes", "Not"]).all()
                or b.order_id.isna().any() or b.groupby("order_id").returned.nunique().max() > 1):
            out["warnings"].append(f"{key}: undefined ratio or invalid inputs.")
            continue
        peers[key] = [b.profit.sum()/b.sales.sum(), b.discount.mean(),
                      b.loc[b.returned == "Yes", "order_id"].nunique()/b.order_id.nunique(),
                      b.sales.sum()/a.sales.sum()-1]
    if not peers:
        return out
    raw = pd.DataFrame.from_dict(peers, orient="index", columns=COMPONENTS)
    scores = raw.copy()
    for c in COMPONENTS:
        if raw[c].nunique() == 1:
            out["warnings"].append(f"{c}: no peer variation, assigned 50.")
        scores[c] = normalize(raw[c], c in ("discount", "returns"))
    totals = pd.DataFrame({k: scores.dot(v).clip(0, 100) for k, v in WEIGHTS.items()})
    ranks = totals.rank(ascending=False, method="min").astype(int)
    for key in totals.sort_values("default", ascending=False).index:
        out["groups"][key] = dict(raw=raw.loc[key].to_dict(), scores=scores.loc[key].to_dict(),
                                  indices=totals.loc[key].to_dict(), ranks=ranks.loc[key].to_dict())
    out["changed"] = {k: bool((ranks[k] != ranks.default).any()) for k in ["equal", "profit"]}
    return out


def figures(results: dict) -> dict:
    """Display default rankings and all normalized components."""
    from matplotlib.figure import Figure
    plots = {}
    for dim, result in results.items():
        groups = result["groups"]
        if not groups:
            continue
        for name in ["ranking", "components"]:
            fig = Figure(figsize=(9, 4), layout="constrained")
            ax = fig.subplots()
            if name == "ranking":
                bars = ax.barh(list(groups), [v["indices"]["default"] for v in groups.values()], color="#167875")
                ax.bar_label(bars, fmt="%.1f")
                ax.invert_yaxis()
                ax.set_xlim(0, 110)
            else:
                table = pd.DataFrame({k: v["scores"] for k, v in groups.items()}).T
                table.columns = ["Profitability", "Discount efficiency", "Return performance", "Growth"]
                table.plot.barh(ax=ax)
                ax.legend(loc="upper left", bbox_to_anchor=(1,1))
            ax.set_title(f"Business Health Index by {dim} | {result['year']} | {name}")
            plots[dim+"_"+name] = fig
    return plots
