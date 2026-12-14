"""Count issues without removing lines."""
import pandas as pd


def profile(df: pd.DataFrame) -> dict:
    """Summarize the normalized sheet."""
    return dict(rows=len(df), columns=len(df.columns), missing=df.isna().sum().to_dict(),
                types=df.dtypes.astype(str).to_dict(), rejected=df.attrs.get("rejected", {}),
                duplicates=int(df.duplicated().sum()))


def validate(lines: pd.DataFrame, calendar: pd.DataFrame) -> dict:
    """Audit both sheets, including calendar join cardinality."""
    dates = calendar.date
    days = (lines.ship_date - lines.order_date).dt.days
    late = int((days > 7).sum())
    q = lines.quantity
    finite = float("inf")
    report = profile(lines)
    report.update(
        duplicate_ids=int(lines.row_id.dropna().duplicated().sum()),
        orders=lines.order_id.nunique(), customers=lines.customer_id.nunique(),
        negative_days=int((days < 0).sum()), above_seven=late,
        above_seven_pct=100 * late / len(lines) if len(lines) else None,
        invalid_sales=int((~lines.sales.between(0, finite, inclusive="neither").fillna(False)).sum()),
        invalid_quantity=int((q.isna() | q.le(0) | q.mod(1).ne(0)).sum()),
        invalid_discount=int((~lines.discount.between(0, 1).fillna(False)).sum()),
        invalid_returns=int((~lines.returned.isin(["Yes", "Not"])).sum()),
        mixed_returns=int(lines.groupby("order_id").returned.nunique(dropna=False).gt(1).sum()),
        region=lines.region.value_counts().to_dict(),
        category=lines.category.value_counts().to_dict(),
        calendar=profile(calendar),
    )
    cal = report["calendar"]
    cal.update(start=str(dates.min()), end=str(dates.max()), unique_dates=dates.nunique(),
               duplicate_dates=int(dates.dropna().duplicated().sum()))
    for col in ("order_date", "ship_date"):
        values = lines[col]
        unmatched = values[values.notna() & ~values.isin(dates)]
        report[col] = dict(invalid_or_missing=int(values.isna().sum()),
                           start=str(values.min()), end=str(values.max()),
                           unmatched_lines=len(unmatched), unmatched_dates=unmatched.nunique(),
                           join_ok=bool(len(values) and values.notna().all() and unmatched.empty
                                        and dates.notna().all() and dates.is_unique))
    return report
