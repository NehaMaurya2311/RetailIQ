"""Build a matched bundle using the existing CLI in a clean staging area."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

from analysis.artifacts import DATA, REQUIRED, manifest, fingerprint
from analysis.data_loader import CALENDAR, ORDERS, FIELDS

BASE = Path(__file__).resolve().parent


def synthetic(path: Path) -> None:
    """Generate fictional baskets from fixed assumptions, without reading private files."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(713)
    dates = pd.date_range("2014-01-01",periods=48,freq="MS").repeat(64)
    n = len(dates)
    orders = np.arange(n)//2
    region = np.array(["West","East","Central","South"])[orders%4]
    cat = rng.integers(0,3,n)
    qty = rng.integers(1,9,n)
    discount = rng.choice([0,.1,.2,.3,.5],n)
    sales = np.round(qty*rng.uniform(15,130,n)*(1-discount)*(1+.05*(dates.year-2014)
                     +.12*np.cos(dates.month*np.pi/6)),2)
    profit = np.round(sales*(.29-discount+rng.normal(0,.11,n)),2)
    df = pd.DataFrame(dict(row_id=np.arange(n)+1, order_id=orders.astype(str), order_date=dates,
        ship_date=dates+pd.Timedelta(days=4), ship_mode="Standard",customer_id=(orders%300).astype(str),
        region=region,segment="Demo",category=np.array(["Furniture","Technology","Office Supplies"])[cat],
        sub_category=np.array(["Seating","Devices","Paper"])[cat],returned=np.where(orders%19==0,"Yes","Not"),
        sales=sales,quantity=qty,discount=discount,profit=profit))
    cal = pd.DataFrame({"date":pd.date_range("2014-01-01","2018-12-31")})
    d = cal.date.dt
    cal = cal.assign(year=d.year,quarter=d.quarter,month=d.month,day_of_week=d.day_of_week+1,
                     week_of_year=d.isocalendar().week,month_name=d.month_name(),day_name=d.day_name())
    with pd.ExcelWriter(path,engine="openpyxl") as writer:
        for name, frame in [(ORDERS,df),(CALENDAR,cal)]:
            frame.reindex(columns=FIELDS[name].split(),fill_value="Demo").to_excel(writer,sheet_name=name,index=False)


def prepare(demo: bool = False) -> None:
    """Build once, validate every output, then publish the manifest last."""
    start = perf_counter()
    dest = BASE / ("demo_workspace/data" if demo else "data")
    dest.mkdir(parents=True,exist_ok=True)
    source = dest/DATA.name
    if not demo and not source.is_file():
        raise SystemExit(f"Supply {DATA} or run python prepare.py --demo")
    with TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)/"data"
        stage.mkdir()
        if demo:
            synthetic(stage/DATA.name)
        else:
            shutil.copyfile(source,stage/DATA.name)
        for option, output in [([], "report.json"),(["--phase2"],"phase2.json"),(["--phase3"],"summary.json")]:
            print("Preparing",output,flush=True)
            run = subprocess.run([sys.executable,str(BASE/"app.py"),*option],cwd=tmp,
                                 stdout=subprocess.PIPE,check=True)
            (stage/output).write_bytes(run.stdout)
            json.loads(run.stdout)
        bundle = manifest(stage,demo)
        if not demo and fingerprint(source) != bundle["files"][DATA.name]:
            raise RuntimeError("Workbook changed during preparation")
        for name in REQUIRED:
            if not demo and name == DATA.name:
                continue
            (dest/name).parent.mkdir(exist_ok=True)
            (stage/name).replace(dest/name)
        tmp_file = stage/"manifest.json"
        tmp_file.write_text(json.dumps(bundle,indent=2),encoding="utf8")
        tmp_file.replace(dest/"manifest.json")
    print(f"Prepared in {perf_counter()-start:.2f}s")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo",action="store_true")
    prepare(parser.parse_args().demo)
