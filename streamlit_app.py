"""RetailIQ dashboard entry point."""
import streamlit as st

from analysis.artifacts import REQUIRED
from dashboard import pages
from dashboard.data import snapshot, query, ROOT, DB, DEMO, check_bundle

st.set_page_config(page_title="RetailIQ", layout="wide", initial_sidebar_state="auto")
st.markdown("""<style>
.block-container {padding-top:3.7rem;max-width:1560px}
h1 {font-size:2rem;letter-spacing:-.035em}
[data-testid=stMetricValue] {font-size:clamp(1.1rem,1.7vw,1.8rem);font-weight:600}
[data-testid=stMetricLabel] {font-weight:500}
</style>""", unsafe_allow_html=True)
routes = {"Business Overview": pages.overview, "Data Quality": pages.quality,
          "Statistical Analysis": pages.statistics, "Sales Forecasting": pages.forecasting,
          "ML Intelligence": pages.ml, "Business Health Index": pages.health,
          "AI Insights": pages.insights}
paths = [ROOT/name for name in [*REQUIRED,"manifest.json"]]
issue = check_bundle(tuple(p.stat().st_mtime_ns if p.is_file() else None for p in paths))
if issue:
    st.warning(issue + (" Run python prepare.py --demo." if DEMO else
                       " Supply the workbook in data/ and run python prepare.py. For synthetic data use demo_app.py."))
    st.stop()
version = DB.stat().st_mtime_ns
try:
    options = snapshot(version)
except Exception:
    st.error("Cannot read the database. Close any writer and rebuild with prepare.py.")
    st.stop()


def reset() -> None:
    """Reset only the shared scope."""
    for key in options:
        st.session_state[key] = []


with st.sidebar:
    st.markdown("## RetailIQ")
    page = st.radio("Workspace", list(routes), label_visibility="collapsed")
    st.divider()
    st.markdown("**Filters**")
    params = {key: st.multiselect(label, options[key], key=key, placeholder="All "+key) or None
              for key, label in zip(options, ["Region", "Category", "Order year"])}
    st.button("Reset filters", on_click=reset, width="stretch")
scope = "  ·  ".join(", ".join(map(str, v)) if v else "All "+k for k, v in params.items())
st.title(page, anchor=False)
if DEMO:
    st.info("Synthetic demonstration · Fictional transactions only. Results differ from the original analysis.")
st.caption(scope)
report = query(version, params)
if not report["overall"][0]["lines"]:
    st.warning("No lines match these filters. Broaden the selection or reset filters.")
else:
    routes[page](version, params, report)
