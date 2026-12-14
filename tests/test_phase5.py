"""Focus and bundle integrity checks using fictional records only."""
import json

import pytest

from analysis import ai_insights as ai, artifacts
from analysis.data_loader import load_excel
from prepare import synthetic


@pytest.fixture
def sample():
    report = dict(overall=[dict(revenue=51,margin_pct=5,loss_pct=3,order_id="PRIVATE")],annual=[])
    extra = dict(regional=dict(statistic=8,p=1e-45,effect=dict(value=.03),method="Kruskal-Wallis"),
                 forecast=dict(holdout=dict(improvement_pct=10),future=dict(point=[10]*12)),
                 review=dict(count=5,n=250,params=dict(contamination=.02),flagged=["PRIVATE"]),
                 risk=dict(winner="optimized",holdout={"optimized":dict(f1=.82,auc=.98)},
                           cv=dict(optimized=.84,default=.82), customer_name="PRIVATE"),
                 health={"region":dict(year=2017,groups={"West":dict(indices=dict(default=80),
                         ranks=dict(default=1,equal=2,profit=1))})})
    return report,extra


@pytest.mark.parametrize("i,key",list(enumerate(["revenue","effect","projection","fixed_f1","west_equal","fixed_f1"])))
def test_focus(sample,i,key):
    report,extra=sample
    f=ai.context(dict(regions=["West"]),report,{"Pearson":dict(coefficient=-.2)},ai.FOCI[i],**extra)
    assert f["metrics"][key] is not None
    assert ("revenue" in f["metrics"]) == (i in [0,5])
    assert "PRIVATE" not in json.dumps(f,allow_nan=False)
    assert len(json.dumps(f)) <= 2400
    answer=ai.generate(f)
    assert answer["observations"]
    assert set(answer["references"]) <= set(f["metrics"])


def test_scope_and_claims(sample):
    report,extra=sample
    f=ai.context(dict(years=[2015]),report,{},ai.FOCI[3],**extra)
    assert "Fixed" in str(ai.generate(f)["observations"])
    assert f["metrics"]["fixed_gain"] == pytest.approx(.02)
    plan=ai.Plan(summary="revenue",observations=["fixed_auc"],actions=["fixed_f1"],
                 limitations=["scope"],references=["fixed_auc","fixed_f1","revenue"])
    with pytest.raises(ValueError):
        ai.render(plan,f,"Gemini")


def test_manifest(tmp_path):
    assert artifacts.status(tmp_path,True)
    for name in artifacts.REQUIRED:
        p=tmp_path/name
        p.parent.mkdir(exist_ok=True)
        p.write_bytes(b"one")
    (tmp_path/"manifest.json").write_text(json.dumps(artifacts.manifest(tmp_path,True)))
    assert artifacts.status(tmp_path,True) == ""
    assert artifacts.status(tmp_path,False)
    (tmp_path/artifacts.DATA.name).write_bytes(b"two")
    assert "Stale" in artifacts.status(tmp_path,True)
    p.unlink()
    assert "Missing" in artifacts.status(tmp_path,True)


def test_synthetic(tmp_path):
    path=tmp_path/"demo.xlsx"
    synthetic(path)
    orders,cal=load_excel(path)
    assert orders.customer_name.unique().tolist()==["Demo"]
    assert len(orders)==3072 and len(cal)==1826
    assert orders.order_date.dt.year.nunique()==4
