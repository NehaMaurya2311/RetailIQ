"""Fixed reports over the selected order lines."""
from pathlib import Path

from .database import DB, reader

FILTER = """
WITH selected AS (
 SELECT *, year(order_date) AS yr FROM orders
 WHERE ($regions IS NULL OR region IN (SELECT unnest($regions::VARCHAR[])))
 AND ($categories IS NULL OR category IN (SELECT unnest($categories::VARCHAR[])))
 AND ($years IS NULL OR year(order_date) IN (SELECT unnest($years::INTEGER[])))
)
"""
TOTALS = """
coalesce(sum(sales), 0) AS revenue, coalesce(sum(profit), 0) AS total_profit,
100 * sum(profit) / nullif(sum(sales), 0) AS margin_pct,
count(*) AS lines, count(DISTINCT order_id) AS orders,
count(DISTINCT customer_id) AS customers,
sum(sales) / nullif(count(DISTINCT order_id), 0) AS average_order_value,
count(DISTINCT order_id) FILTER (WHERE returned='Yes') AS returned_orders,
100.0 * returned_orders / nullif(orders, 0) AS return_pct,
count(*) FILTER (WHERE profit < 0) AS loss_lines,
100.0 * loss_lines / nullif(lines, 0) AS loss_pct
"""
QUERIES = {
    "overall": f"SELECT {TOTALS} FROM selected",
    "region": f"SELECT region, {TOTALS} FROM selected GROUP BY region ORDER BY region",
    "category": f"SELECT category, {TOTALS} FROM selected GROUP BY category ORDER BY category",
    "monthly": """SELECT strftime(order_date, '%Y-%m') AS period,
        sum(sales) AS revenue, sum(profit) AS total_profit
        FROM selected WHERE order_date IS NOT NULL GROUP BY period ORDER BY period""",
    "annual": """, annual AS (
        SELECT yr, sum(sales) AS revenue FROM selected WHERE yr IS NOT NULL GROUP BY yr
    )
    SELECT a.yr, a.revenue,
        100 * (a.revenue - b.revenue) / nullif(b.revenue, 0) AS growth_pct
    FROM annual a LEFT JOIN annual b ON b.yr = a.yr - 1 ORDER BY a.yr""",
}


def reports(path: Path = DB, *, regions: list[str] | None = None,
            categories: list[str] | None = None, years: list[int] | None = None) -> dict:
    """Return records for each report. Empty lists leave a dimension unrestricted."""
    params = dict(regions=regions or None, categories=categories or None, years=years or None)
    result = {}
    with reader(path) as con:
        for name, query in QUERIES.items():
            cursor = con.execute(FILTER + query, params)
            names = [c[0] for c in cursor.description]
            result[name] = [dict(zip(names, row)) for row in cursor.fetchall()]
    return result
