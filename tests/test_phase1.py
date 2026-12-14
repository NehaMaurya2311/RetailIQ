"""Small independent examples for the Phase 1 pipeline."""
import duckdb
import pandas as pd
import pytest

from analysis.data_loader import load_excel, FIELDS, ORDERS, CALENDAR
from analysis.database import initialize, reader
from analysis.kpis import reports
from analysis.validation import validate


@pytest.fixture
def sample():
    dates = pd.to_datetime(["2020-01-01", "2020-01-01", "2021-02-01"])
    lines = pd.DataFrame(dict(
        row_id=[1, 2, 3], order_id=["a", "a", "b"], customer_id=["c"] * 3,
        order_date=dates, ship_date=dates + pd.to_timedelta([7, 8, -1], unit="D"),
        returned=["Yes", "Yes", "Not"], region=["West", "West", "East"],
        category=["X", "Y", "X"], sales=[20., 80., 150.], profit=[-5., 15., 40.],
        quantity=[1, 2, 3], discount=[0., .5, 1.]))
    return lines, pd.DataFrame({"date": dates.unique()})


@pytest.fixture
def db(sample, tmp_path):
    path = tmp_path / "example.duckdb"
    initialize(*sample, path)
    return path


def test_loader(sample, tmp_path):
    lines, cal = sample
    path = tmp_path / "sample.xlsx"
    lines["ship_date"] = ["bad", "2020-01-09", None]
    with pd.ExcelWriter(path, engine="openpyxl") as writer:
        for name, frame in [(ORDERS, lines), (CALENDAR, cal)]:
            frame = frame.reindex(columns=FIELDS[name].split())
            frame.columns = frame.columns.str.replace("_", " ").str.title()
            frame.to_excel(writer, index=False, sheet_name=name)
    lines, cal = load_excel(path)
    audit = validate(lines, cal)
    assert audit["rejected"]["ship_date"] == {2: "bad"}
    assert audit["ship_date"]["invalid_or_missing"] == 2
    assert audit["order_date"]["join_ok"]


def test_durations(sample):
    audit = validate(*sample)
    assert audit["above_seven"] == audit["negative_days"] == 1
    assert audit["above_seven_pct"] == pytest.approx(100 / 3)
    assert audit["invalid_discount"] == 0
    assert not audit["ship_date"]["join_ok"]


def test_issues(sample):
    lines, cal = sample
    lines.loc[0, ["sales", "discount", "quantity", "returned"]] = [-1, 1.1, 0, "Not"]
    lines.loc[1, "region"] = None
    lines = pd.concat([lines, lines.tail(1)])
    audit = validate(lines, pd.concat([cal, cal]))
    assert audit["missing"]["region"] == 1
    assert audit["duplicates"] == audit["duplicate_ids"] == 1
    assert audit["invalid_sales"] == audit["invalid_quantity"] == audit["invalid_discount"] == 1
    assert audit["mixed_returns"] == 1
    assert not audit["order_date"]["join_ok"]


def test_metrics(db):
    result = reports(db)
    row = result["overall"][0]
    assert row["revenue"] == 250 and row["total_profit"] == 50
    assert row["margin_pct"] == 20 and row["average_order_value"] == 125
    assert row["loss_lines"] == 1 and row["loss_pct"] == pytest.approx(100 / 3)
    assert row["customers"] == 1
    assert result["annual"][1]["growth_pct"] == 50
    assert result["monthly"][0] == dict(period="2020-01", revenue=100, total_profit=10)
    assert result["category"][0]["revenue"] == 170


def test_order_grain(db):
    row = reports(db)["overall"][0]
    assert (row["lines"], row["orders"], row["returned_orders"], row["return_pct"]) == (3, 2, 1, 50)


def test_filters(db):
    assert reports(db, regions=[])["overall"][0]["lines"] == 3
    assert reports(db, regions=["West"], categories=["X"])["overall"][0]["revenue"] == 20
    assert reports(db, years=[2021])["annual"] == [dict(yr=2021, revenue=150, growth_pct=None)]
    result = reports(db, regions=["' OR TRUE --"])
    assert result["overall"][0]["orders"] == 0 and not result["monthly"]


def test_empty(sample, tmp_path):
    lines, cal = sample
    path = tmp_path / "empty.db"
    assert validate(lines.head(0), cal)["above_seven_pct"] is None
    initialize(lines.head(0), cal, path)
    row = reports(path)["overall"][0]
    assert row["revenue"] == 0
    assert row["margin_pct"] is row["return_pct"] is row["average_order_value"] is None


def test_read_only(db):
    with reader(db) as con, pytest.raises(duckdb.Error, match="(?i)read.only"):
        con.execute("DELETE FROM orders")
