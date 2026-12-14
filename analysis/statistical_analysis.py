"""Exploratory line correlations and regional order comparisons."""
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests


def correlations(lines: pd.DataFrame, alpha: float = .05) -> dict:
    """Use finite paired values and two-sided exploratory tests."""
    pairs = lines[["discount", "profit"]].to_numpy(dtype=float, na_value=np.nan)
    x, y = pairs[np.isfinite(pairs).all(axis=1)].T
    out = dict(n=len(x), excluded=len(lines)-len(x), alpha=alpha, warnings=[],
               assumptions="Pearson measures linear association and is sensitive to outliers. "
               "Spearman measures monotonic association using ranks.",
               limitations="Lines share orders and customers. P-values assume independent pairs "
               "and are exploratory. Association does not establish causation.")
    if len(x) < 3 or not np.ptp(x) or not np.ptp(y):
        out["warnings"].append("Need three finite pairs and two varying variables.")
        return out
    for name, method, kind in [("Pearson", stats.pearsonr, "linear"),
                               ("Spearman", stats.spearmanr, "monotonic")]:
        r, p = map(float, method(x, y))
        if not np.isfinite([r, p]).all():
            out["warnings"].append(f"{name} undefined.")
            continue
        direction = "negative" if r < 0 else "positive" if r > 0 else "zero"
        strength = ["negligible", "weak", "moderate", "strong"][sum(abs(r) >= v for v in (.1, .3, .5))]
        out[name] = dict(coefficient=r, p=p, significant=p < alpha, direction=direction,
                         strength=strength, interpretation=f"{strength.capitalize()} {direction} "
                         f"{kind} association between discount and line profit.")
        if p == 0:
            out["warnings"].append(f"{name} p-value rounded to zero at machine precision.")
    return out


def order_profits(lines: pd.DataFrame) -> pd.DataFrame:
    """Reject ambiguous orders before summing selected lines."""
    if lines[["order_id", "region"]].isna().any().any() or not np.isfinite(lines.profit).all():
        raise ValueError("Missing order, region or finite profit.")
    if lines.groupby("order_id").region.nunique().gt(1).any():
        raise ValueError("An order spans multiple regions.")
    return lines.groupby(["order_id", "region"], as_index=False).profit.sum()


def choose_test(normal: bool, equal_variance: bool) -> str:
    """Select a rank test when normality fails."""
    if not normal:
        return "Kruskal-Wallis"
    return "ANOVA" if equal_variance else "Welch ANOVA"


def pairwise(groups: dict, method: str, alpha: float) -> list:
    """Correct the family of two-sided pairwise tests using Holm."""
    rows = []
    for a, b in combinations(groups, 2):
        x, y = groups[a], groups[b]
        if method == "Kruskal-Wallis":
            test = stats.mannwhitneyu(x, y, alternative="two-sided")
            name = "Mann-Whitney U"
        else:
            test = stats.ttest_ind(x, y, equal_var=method == "ANOVA")
            name = "Student t" if method == "ANOVA" else "Welch t"
        rows.append(dict(groups=[a, b], method=name, statistic=float(test.statistic), p=float(test.pvalue)))
    adjusted = multipletests([r["p"] for r in rows], alpha=alpha, method="holm")[1]
    for row, p in zip(rows, adjusted):
        row.update(holm_p=float(p), significant=bool(p < alpha))
    return rows


def regional(lines: pd.DataFrame, alpha: float = .05) -> dict:
    """Compare order profit across regions with assumption checks."""
    out = dict(alpha=alpha, warnings=[], groups={}, pairwise=[],
               assumptions="Independent orders. Shapiro-Wilk can flag small deviations in large samples. "
               "Require at least five orders per region.",
               limitations="Repeat customers may induce dependence. Category filters give partial orders. "
               "Regional differences cannot establish causal effects.")
    try:
        orders = order_profits(lines)
    except ValueError as exc:
        out["warnings"].append(str(exc))
        return out
    groups = {key: g.profit.to_numpy(dtype=float) for key, g in orders.groupby("region")}
    n, k = len(orders), len(groups)
    out.update(n=n, sizes={key: len(x) for key, x in groups.items()})
    if k < 2 or any(len(x) < 5 or not np.ptp(x) for x in groups.values()):
        out["warnings"].append("Need at least two regions with five or more varying orders each.")
        return out
    for key, x in groups.items():
        w, p = stats.shapiro(x)
        out["groups"][key] = dict(n=len(x), mean=float(x.mean()), median=float(np.median(x)),
            sd=float(x.std(ddof=1)), iqr=float(stats.iqr(x)), skew=float(stats.skew(x, bias=False)),
            shapiro_w=float(w), shapiro_p=float(p))
    arrays = list(groups.values())
    lev, lp = stats.levene(*arrays, center="median")
    if not np.isfinite(lp):
        out["warnings"].append("Undefined median-centered Levene test.")
        return out
    normal = all(g["shapiro_p"] >= alpha for g in out["groups"].values())
    method = choose_test(normal, lp >= alpha)
    if not normal:
        value, p = stats.kruskal(*arrays)
        effect = ("rank epsilon squared", value / (n - 1))
        target = "order-profit distributions"
        reason = "At least one Shapiro-Wilk rejection. Conservative rank comparison."
    else:
        equal = method == "ANOVA"
        value, p = stats.f_oneway(*arrays, equal_var=equal)
        grand = orders.profit.mean()
        effect = ("descriptive eta squared", sum(len(x)*(x.mean()-grand)**2 for x in arrays)
                  / ((orders.profit-grand)**2).sum())
        target = "mean order profits"
        reason = "No Shapiro-Wilk rejection. Levene " + ("did not reject equal variances." if equal else "rejected equal variances.")
    if not np.isfinite([value, p, effect[1]]).all():
        out["warnings"].append("Undefined test or effect size.")
        return out
    out.update(levene=dict(statistic=float(lev), p=float(lp)), method=method, rationale=reason,
               null=f"Regional {target} are equal.", alternative=f"At least two regional {target} differ.",
               statistic=float(value), p=float(p), significant=bool(p < alpha),
               effect=dict(name=effect[0], value=float(effect[1])),
               interpretation=("Evidence of differences in " if p < alpha else "Insufficient evidence of differences in ")
               + target + ". Rank differences need not imply mean or median differences.")
    if p < alpha:
        out["pairwise"] = pairwise(groups, method, alpha)
    return out


def figures(lines: pd.DataFrame) -> dict:
    """Produce separate figures without a GUI or global figure registry."""
    from matplotlib.figure import Figure
    import seaborn as sns

    data = lines.replace([np.inf, -np.inf], np.nan).dropna(subset=["discount", "profit"]).copy()
    plots = {}
    if not data.empty:
        data["discount_band"] = pd.cut(data.discount, [-np.inf, 0, .2, .4, np.inf],
                                       labels=["0%", "0–20%", "20–40%", ">40%"])
        plots.update(scatter=Figure(figsize=(9, 5)), histogram=Figure(figsize=(9, 5)),
                     discount=Figure(figsize=(9, 5)))
        sns.scatterplot(data=data, x="discount", y="profit", alpha=.35, ax=plots["scatter"].subplots())
        sns.histplot(data=data, x="profit", bins=80, ax=plots["histogram"].subplots())
        boxplot(plots["discount"], data, "discount_band", "Line profit")
    try:
        orders = order_profits(lines)
    except ValueError:
        return plots
    if len(orders):
        plots["region"] = Figure(figsize=(9, 5))
        boxplot(plots["region"], orders, "region", "Order profit")
    for name, fig in plots.items():
        fig.axes[0].set_title(dict(scatter="Discount and line profit", histogram="Distribution of line profit",
                                   discount="Line profit by discount band", region="Order profit by region")[name])
    return plots


def boxplot(fig, data: pd.DataFrame, field: str, label: str) -> None:
    """Use Matplotlib's current orientation API directly."""
    groups = list(data.groupby(field, observed=True))
    ax = fig.subplots()
    ax.boxplot([g.profit for _, g in groups], tick_labels=[str(k) for k, _ in groups],
               orientation="vertical", patch_artist=True, boxprops={"facecolor":"#87cec4"},
               medianprops={"color":"#17334b"})
    ax.set_ylabel(label)
