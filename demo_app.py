"""Synthetic-only Streamlit entry point. Run in its own process."""
import os
from pathlib import Path
import runpy

import streamlit as st

os.environ["RETAILIQ_DEMO"] = "1"


@st.cache_resource(show_spinner="Preparing the fictional demonstration dataset and charts…")
def ensure_demo() -> bool:
    """Build only on an empty instance. Never read the private workbook."""
    from prepare import prepare
    if not Path("demo_workspace/data/manifest.json").is_file():
        prepare(demo=True)
    return True


ensure_demo()
runpy.run_path(str(Path(__file__).with_name("streamlit_app.py")), run_name="__main__")
