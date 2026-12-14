"""RetailIQ local audit and analytical reports."""
import argparse
import json
from pathlib import Path

from analysis.data_loader import load_excel
from analysis.database import initialize, reader
from analysis.kpis import reports, FILTER
from analysis.validation import validate


def phase2(regions: list[str] | None, categories: list[str] | None, years: list[int] | None) -> dict:
    """Analyze the existing snapshot without reopening the workbook."""
    from analysis import statistical_analysis as stats, forecasting

    params = dict(regions=regions or None, categories=categories or None, years=years or None)
    with reader() as con:
        lines = con.execute(FILTER + """
            SELECT order_id, region, discount, profit FROM selected ORDER BY row_id
        """, params).df()
    monthly = reports(**params)["monthly"]
    result = dict(filters=params, correlations=stats.correlations(lines),
                  regional=stats.regional(lines), forecasting=forecasting.forecast(monthly))
    plots = stats.figures(lines) | forecasting.figures(result["forecasting"])
    folder = Path("data/phase2")
    if any(params.values()):
        folder = folder / "filtered"
    folder.mkdir(parents=True, exist_ok=True)
    for name, fig in plots.items():
        fig.savefig(folder / f"{name}.png", dpi=140, bbox_inches="tight")
    result["figures"] = list(plots)
    return result


def phase3(params: dict) -> dict:
    """Run full classification only on explicit unfiltered runs."""
    import pandas as pd
    from analysis import anomaly_detection as anomaly, profit_risk, health_index

    root = Path("data/phase3")
    filtered = any(params.values())
    folder = root / "filtered" if filtered else root
    folder.mkdir(parents=True, exist_ok=True)
    with reader() as con:
        lines = con.execute(FILTER + """
            SELECT row_id, order_id, order_date, region, segment, category, sub_category,
                   ship_mode, quantity, discount, profit, sales, returned
            FROM selected ORDER BY row_id
        """, params).df()
    risk_file = root / "risk.json"
    if not filtered:
        risk = profit_risk.run(lines)
        risk_file.write_text(json.dumps(risk, allow_nan=False, indent=2), encoding="utf8")
    else:
        risk = dict(scope="Classification skipped for filters. Run --phase3 without filters for full history.")
    review = anomaly.detect(lines)
    health = {dim: health_index.index(lines, dim) for dim in ["region", "category"]}
    plots = anomaly.figures(lines, review) | health_index.figures(health)
    if not filtered:
        plots.update(profit_risk.figures(risk))
        pd.DataFrame([dict(model=k, cv_f1=risk["cv"][k], **v)
                      for k, v in risk["holdout"].items()]).to_csv(folder / "models.csv", index=False)
    pd.DataFrame(review["flagged"][:20]).to_csv(folder / "review.csv", index=False)
    rows = [dict(dimension=dim, group=key, **v["indices"],
                 **{k+"_rank": rank for k, rank in v["ranks"].items()})
            for dim, h in health.items() for key, v in h["groups"].items()]
    pd.DataFrame(rows).to_csv(folder / "sensitivity.csv", index=False)
    for name, fig in plots.items():
        fig.savefig(folder / f"{name}.png", dpi=130)
    result = dict(filters=params, risk=risk, anomalies=review, health=health, figures=list(plots))
    (folder / "results.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf8")
    return dict(path=str(folder), flagged=review.get("count"), classification=risk.get("winner", risk["scope"]),
                warnings=review["warnings"] + [w for h in health.values() for w in h["warnings"]])


def main() -> None:
    """Rebuild the database or analyze its read-only snapshot."""
    parser = argparse.ArgumentParser()
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--phase2", action="store_true")
    phases.add_argument("--phase3", action="store_true")
    parser.add_argument("--regions", nargs="*")
    parser.add_argument("--categories", nargs="*")
    parser.add_argument("--years", nargs="*", type=int)
    args = parser.parse_args()
    if args.phase3:
        print(json.dumps(phase3(dict(regions=args.regions or None, categories=args.categories or None,
                                     years=args.years or None)), indent=2))
        return
    if args.phase2:
        print(json.dumps(phase2(args.regions, args.categories, args.years), indent=2, allow_nan=False))
        return
    lines, calendar = load_excel()
    audit = validate(lines, calendar)
    initialize(lines, calendar)
    print(json.dumps({"validation": audit, "kpis": reports()}, indent=2))


if __name__ == "__main__":
    main()
