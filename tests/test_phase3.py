"""Small synthetic annual panels for Phase 3."""
import json

import numpy as np
import pandas as pd
import pytest

from analysis import anomaly_detection as ad, health_index as hi, profit_risk as risk
from analysis.forecasting import fit_hw


@pytest.fixture
def panel():
    i = np.arange(192)
    return pd.DataFrame(dict(row_id=i, order_id=i//2, order_date=pd.date_range(
        "2014-01-01", periods=48, freq="MS").repeat(4), sales=i+10., profit=np.where(i%4, 2., -1.),
        discount=(i%4)/10, quantity=i%3+1, region=np.where(i%4 < 2, "A", "B"),
        category="Books", sub_category="Fiction", ship_mode="Air", segment="Home",
        returned=np.where(i%8 < 2, "Yes", "Not")))


def test_isolation(panel):
    panel.loc[0, "profit"] = np.nan
    r = ad.detect(panel)
    assert r["excluded"] == 1 and len(r["scores"]) == 191
    assert r["count"] == len(r["flagged"]) == 4
    assert all(v["score"] > r["threshold"] for v in r["flagged"])
    json.dumps(r, allow_nan=False)


def test_unusable(panel):
    assert ad.detect(panel.head())["warnings"]
    assert ad.detect(panel.assign(**dict.fromkeys(ad.FIELDS, 1)))["warnings"]


def test_target_allowlist(panel):
    panel.loc[1, "profit"] = 0
    assert risk.target(panel).head(3).tolist() == [1, 0, 0]
    assert set(risk.features(panel)) == {"quantity", "discount", "category", "sub_category",
                                         "ship_mode", "region", "segment", "order_month"}


def test_time_and_groups(panel):
    for year in [2015, 2016, 2017]:
        a, b = risk.split(panel, year)
        assert a.order_date.max() < b.order_date.min()
        assert not set(a.order_id).intersection(b.order_id)
    panel.loc[0, "order_id"] = panel.order_id.iloc[-1]
    with pytest.raises(ValueError):
        risk.split(panel)


def test_fit_training_only(panel):
    a, b = risk.split(panel)
    model = risk.pipeline("logistic", {}).fit(risk.features(a), risk.target(a))
    unseen = risk.features(b.assign(category="Unseen", quantity=1000))
    assert len(model.predict(unseen)) == len(b)
    assert "Unseen" not in model[0].named_transformers_["cat"].categories_[0]
    assert model[0].named_transformers_["num"].mean_[1] == pytest.approx(a.quantity.mean())


def test_metrics_and_stability():
    m = risk.evaluate(pd.Series([0, 0, 1, 1]), np.array([0, 1, 1, 1]), np.array([.1,.6,.7,.8]))
    assert m["confusion"] == [[1, 1], [0, 2]]
    assert m["f1"] == .8 and m["auc"] == 1 and m["ap"] == 1
    assert m["precision"] == pytest.approx(2/3) and m["recall"] == 1
    s = risk.stability([dict(f1=x, auc=x) for x in (0, 1)])
    assert s["auc"] == dict(mean=.5, sd=.5, min=0, max=1)


def test_optuna_isolation(panel):
    with pytest.raises(ValueError):
        risk.optimize(panel, 1)
    r = risk.optimize(risk.split(panel)[0], 1)
    assert r["completed"] == 1 and len(r["folds"]) == 2
    json.dumps(r, allow_nan=False)


def test_normalization():
    x = pd.Series([-1., 0., 1.])
    assert hi.normalize(x).tolist() == [0, 50, 100]
    assert hi.normalize(x, True).tolist() == [100, 50, 0]
    assert hi.normalize(x*0).tolist() == [50]*3


def test_index_and_sensitivity(panel):
    panel.loc[panel.region == "A", "profit"] = -2
    result = hi.index(panel, "region", minimum=10)
    a = result["groups"]["A"]
    assert a["raw"]["margin"] < 0
    assert a["scores"]["discount"] == 100 and a["scores"]["returns"] == 0
    for row in result["groups"].values():
        for k, weights in result["weights"].items():
            score = row["indices"][k]
            assert 0 <= score <= 100
            assert score == pytest.approx(sum(w*row["scores"][c] for c, w in weights.items()))
    assert set(result["changed"]) == {"equal", "profit"}
    json.dumps(result, allow_nan=False)


def test_missing_period_and_zero(panel):
    assert not hi.index(panel[panel.order_date.dt.year != 2016], "region", 10)["groups"]
    assert hi.index(panel, "region")["warnings"]
    for year in [2016, 2017]:
        d = panel.copy()
        d.loc[d.order_date.dt.year == year, "sales"] = 0
        result = hi.index(d, "region", 10)
        assert result["warnings"] and not result["groups"]


def test_forecast_impulse():
    y = 10 + np.arange(48)*.2 + np.sin(np.arange(48))
    fit = fit_hw(y)
    errors = np.zeros((12, 2))
    errors[0, 1] = 1
    paths = fit.simulate(12, repetitions=2, error="add", random_errors=errors)
    np.testing.assert_allclose(paths[:, 0], fit.forecast(12), atol=1e-8)
    assert paths[0, 1]-paths[0, 0] == pytest.approx(1)
    assert paths[1, 1]-paths[1, 0] == pytest.approx(
        fit.params["smoothing_level"]+fit.params["smoothing_trend"], abs=1e-8)
