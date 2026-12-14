"""Independent reconciliations and a fixed configuration discount ablation."""
import json

import pandas as pd
from sklearn.metrics import f1_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

from .database import reader
from .kpis import reports
from .profit_risk import CAT, features, split, target


def verify(df: pd.DataFrame, groups: list[str] | None = None) -> int:
    """Check SQL aggregates against pandas for all or partial baskets."""
    x = df[df.category.isin(groups)] if groups else df
    k = reports(categories=groups)["overall"][0]
    n = x.order_id.nunique()
    sales = x.sales.sum()
    returned = x.loc[x.returned.eq("Yes"), "order_id"].nunique()
    expected = dict(revenue=sales,total_profit=x.profit.sum(),margin_pct=100*x.profit.sum()/sales,
                    lines=len(x),orders=n,customers=x.customer_id.nunique(),average_order_value=sales/n,
                    returned_orders=returned,return_pct=100*returned/n,loss_lines=x.profit.lt(0).sum(),
                    loss_pct=100*x.profit.lt(0).mean())
    for key, value in expected.items():
        if abs(k[key]-value)>1e-6:
            raise ValueError(f"KPI mismatch: {key}")
    return len(set(x.order_id) & set(df.loc[~df.category.isin(groups or df.category), "order_id"]))


def experiment(df: pd.DataFrame, params: dict) -> dict:
    """Freeze existing hyperparameters and compare pre-2017 F1 only."""
    train, _ = split(df)
    scores = {}
    for label, nums in [("all", ["discount","quantity"]), ("discount_only", ["discount"]),
                        ("without_discount", ["quantity"])]:
        folds = []
        for year in [2015,2016]:
            a, b = split(train, year)
            blocks = [("num", StandardScaler(), nums)]
            if label != "discount_only":
                blocks.append(("cat",OneHotEncoder(handle_unknown="ignore"),CAT))
            model = make_pipeline(ColumnTransformer(blocks),
                                  RandomForestClassifier(**params,random_state=42,n_jobs=2))
            model.fit(features(a),target(a))
            folds.append(float(f1_score(target(b), model.predict(features(b)), zero_division=0)))
        scores[label] = dict(folds=folds,mean=sum(folds)/len(folds))
    return scores


if __name__ == "__main__":
    from pathlib import Path
    with reader() as con:
        df = con.sql("SELECT * FROM orders ORDER BY row_id").df()
    partial = {c:verify(df,[c] if c else None) for c in ["",*df.category.unique()]}
    params = json.loads(Path("data/phase3/risk.json").read_text())["study"]["best"]
    print(json.dumps(dict(partial_orders=partial,cv=experiment(df,params))))
