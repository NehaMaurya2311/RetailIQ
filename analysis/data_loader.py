"""Workbook schema and ingestion."""
from pathlib import Path
import re

import pandas as pd

DATA = Path("data/Retail-Supply-Chain-Sales-Dataset.xlsx")
ORDERS = "Retails Order Full Dataset"
CALENDAR = "Calendar Table"
FIELDS = {
    ORDERS: """row_id order_id order_date ship_date ship_mode customer_id customer_name
    segment country city state postal_code region retail_sales_people product_id
    category sub_category product_name returned sales quantity discount profit""",
    CALENDAR: """date year quarter quarter_q quarter_year month month_name month_year
    week_of_year week_of_year_w day_of_week day_name""",
}
NUMBERS = "row_id sales quantity discount profit year quarter month week_of_year day_of_week".split()


def load_excel(path: Path = DATA) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read both sheets and retain rejected cell values for the audit."""
    sheets = pd.read_excel(path, sheet_name=list(FIELDS), dtype=object,
                           keep_default_na=False, na_values=[""])
    for name, frame in sheets.items():
        frame.columns = [re.sub("[^a-z0-9]+", "_", str(c).lower()).strip("_")
                         for c in frame.columns]
        expected = FIELDS[name].split()
        if len(frame.columns) != len(expected) or set(frame) != set(expected):
            raise ValueError(f"Unexpected columns in {name}: {list(frame)}")
        rejected = {}
        for col, raw in frame.items():
            if col.endswith("date"):
                clean = pd.to_datetime(raw.where(raw.map(lambda v: not isinstance(v, (int, float)))),
                                       errors="coerce", format="mixed")
            elif col in NUMBERS:
                clean = pd.to_numeric(raw, errors="coerce").astype("float64")
                if col not in ("sales", "profit", "discount") and clean.dropna().mod(1).eq(0).all():
                    clean = clean.astype("Int64")
            else:
                clean = raw.astype("string")
            bad = raw[raw.notna() & clean.isna()]
            if len(bad):
                rejected[col] = {int(i + 2): str(v) for i, v in bad.items()}
            frame[col] = clean
        frame.attrs["rejected"] = rejected
    return sheets[ORDERS], sheets[CALENDAR]
