"""Phase 2 statistical, time series and serialization checks."""
import json

import numpy as np
import pandas as pd
import pytest

from analysis import statistical_analysis as stats, forecasting as fc
from analysis.database import initialize
from analysis.kpis import reports


def test_correlations():
    lines = pd.DataFrame(dict(discount=[0, .1, .2, .3, np.nan], profit=[3, 2, 1, 0, 2]))
    result = stats.correlations(lines)
    assert result["n"] == 4
    for key in ["Pearson", "Spearman"]:
        assert result[key]["coefficient"] == pytest.approx(-1)
    assert stats.correlations(lines.head(2))["warnings"]
    assert stats.correlations(lines.assign(profit=2))["warnings"]
    json.dumps(result, allow_nan=False)


def test_orders():
    data = pd.DataFrame(dict(order_id=["a", "a", "b"], region=["X", "X", "Y"], profit=[3, -1, 5]))
    assert stats.order_profits(data).profit.tolist() == [2, 5]
    assert stats.regional(data)["warnings"]
    data.loc[1, "region"] = "Y"
    assert "multiple" in stats.regional(data)["warnings"][0]


@pytest.mark.parametrize("normal,equal,expected", [(True, True, "ANOVA"),
                          (True, False, "Welch ANOVA"), (False, True, "Kruskal-Wallis")])
def test_selection(normal, equal, expected):
    assert stats.choose_test(normal, equal) == expected


def test_holm():
    groups = {"A": np.arange(10), "B": np.arange(10)+5, "C": np.arange(10)+20}
    rows = sorted(stats.pairwise(groups, "Kruskal-Wallis", .05), key=lambda r: r["p"])
    assert rows[0]["holm_p"] == pytest.approx(rows[0]["p"]*3)
    assert all(r["holm_p"] >= r["p"] for r in rows)


def test_monthly_sql(tmp_path):
    path = tmp_path / "sales.db"
    df = pd.DataFrame(dict(order_date=pd.to_datetime(["2021-02-01", "2021-01-01", "2021-01-02"]),
        sales=[1, 2, 3], profit=[0]*3, region=["X"]*3, category=["A"]*3,
        returned=["Not"]*3, order_id=["a", "b", "c"], customer_id=["q"]*3))
    initialize(df, pd.DataFrame({"date": df.order_date}), path)
    assert [r["revenue"] for r in reports(path)["monthly"]] == [5, 1]


def test_metrics():
    result = fc.metrics(np.array([0., 10.]), np.array([3., 6.]))
    assert result == dict(mae=3.5, rmse=np.sqrt(12.5), mape_pct=40., mape_n=1)
    assert fc.metrics(np.zeros(2), np.ones(2))["mape_pct"] is None


@pytest.fixture
def history():
    return [dict(period=str(m), revenue=100 + i % 12 + (i % 12)**2)
            for i, m in enumerate(pd.period_range("2014-01", periods=48, freq="M"))]


def test_history(history):
    for bad in [[], history[:-1], history[:3]+history[4:], history+[history[-1]],
                [dict(history[0], revenue=np.inf)]+history[1:]]:
        assert fc.forecast(bad)["warnings"]


def test_split_interval_json(history):
    result = fc.forecast(history)
    assert result["train_n"] == 36 and result["periods"][36] == "2017-01"
    assert result["holdout"]["predictions"]["naive"] == result["actual"][24:36]
    assert result["selected"] == "naive"
    f = result["future"]
    assert len(f["point"]) == 12 and f["periods"][0] == "2018-01"
    assert np.all(np.array(f["lower"]) <= f["upper"])
    json.dumps(result, allow_nan=False)


def test_holdout_isolation(history):
    for i, row in enumerate(history):
        row["revenue"] += i * 3 + np.sin(i)
    result = fc.forecast(history)
    for row in history[-12:]:
        row["revenue"] += 100
    changed = fc.forecast(history)
    assert changed["holdout"]["predictions"] == result["holdout"]["predictions"]
    assert result["selected"] == "hw"
    assert np.all(np.array(result["future"]["upper"]) > result["future"]["lower"])
    json.dumps(result, allow_nan=False)
