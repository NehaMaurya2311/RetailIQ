"""Offline provider checks and dashboard smoke tests."""
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import pytest

from analysis import ai_insights as ai, llm_providers as providers
from analysis.database import DB

PLAN = dict(summary="revenue", observations=["loss_pct"], actions=["loss_pct"],
            limitations=["scope"], references=["revenue","loss_pct"])


@pytest.fixture
def facts():
    report = {"overall":[dict(revenue=100, loss_pct=10, orders=9, customer_name="PRIVATE",
                               total_profit=float("nan"), postal_code="PRIVATE")],
              "annual":[], "rows":[{"order_id":"PRIVATE"}]}
    return ai.context(dict(regions=["West"],secret="PRIVATE"),report,{"customer_id":"PRIVATE"})


def test_allowlist(facts):
    assert "PRIVATE" not in json.dumps(facts,allow_nan=False)
    assert facts["metrics"]["total_profit"] is None and facts["metrics"]["growth_pct"] is None
    with pytest.raises(ValueError):
        ai.context(dict(regions=["PRIVATE"]),{},{})


@pytest.mark.parametrize("provider",["Gemini","OpenAI"])
def test_missing(facts,provider):
    with patch.object(providers,"setting",return_value=""):
        assert ai.generate(facts,provider)["source"].startswith("Rule-based fallback")


@pytest.mark.parametrize("provider",["Gemini","OpenAI"])
def test_sdk(facts,provider):
    with patch.object(providers,"setting",return_value="mock-model"), patch(
            "openai.OpenAI" if provider=="OpenAI" else "google.genai.Client") as client:
        api = client.return_value.__enter__.return_value
        if provider=="OpenAI":
            call = api.responses.create
            call.return_value.output_text = json.dumps(PLAN)
        else:
            call = api.models.generate_content
            from google.genai import types
            call.return_value.candidates = [types.Candidate(finish_reason="STOP")]
            call.return_value.text = json.dumps(PLAN)
        result = ai.generate(facts,provider)
        assert result["source"] == provider and "100.00" in result["summary"]
        call.assert_called_once()
        assert "PRIVATE" not in str(call.call_args)


@pytest.mark.parametrize("error",[TimeoutError("PRIVATE"), PermissionError("PRIVATE"), RuntimeError("429 PRIVATE")])
def test_failure(facts,error):
    with patch.object(providers,"model_name",return_value="mock"), patch.object(providers,"request",side_effect=error):
        answer = ai.generate(facts,"OpenAI")
        assert "PRIVATE" not in str(answer) and "fallback" in answer["source"]
        assert answer["observations"] == ai.generate(facts)["observations"]


@pytest.mark.parametrize("response",["bad",json.dumps(dict(PLAN,summary="Revenue grew 33%")),
                         json.dumps(dict(PLAN,references=["missing"])),json.dumps(dict(PLAN,actions=["profit"]))])
def test_unsupported(facts,response):
    with patch.object(providers,"model_name",return_value="mock"), patch.object(providers,"request",return_value=response):
        assert "fallback" in ai.generate(facts,"Gemini")["source"]


@pytest.mark.skipif(not (DB.parent/"manifest.json").exists(),reason="Requires prepared local snapshot")
def test_dashboard():
    from streamlit.testing.v1 import AppTest
    from dashboard import pages
    with patch.object(providers,"request") as request, patch("analysis.profit_risk.run") as train:
        app = AppTest.from_file(str(Path("streamlit_app.py").resolve()),default_timeout=120)
        start = perf_counter()
        app.run()
        print("Initial overview", perf_counter()-start)
        assert not app.exception and app.metric
        start = perf_counter()
        app.run()
        print("Cached overview", perf_counter()-start)
        for page in app.radio[0].options:
            start = perf_counter()
            app.sidebar.radio[0].set_value(page).run()
            print(page,perf_counter()-start)
            assert not app.exception
            if page == "ML Intelligence":
                next(x for x in app.radio if x.label=="Contamination (%)").set_value(5).run()
                assert not app.exception
                with patch.object(pages,"ART",Path("missing-artifacts")):
                    app.run()
                    assert any("Missing classification" in w.value for w in app.warning)
            if page == "Business Health Index":
                next(x for x in app.radio if x.label=="Compare").set_value("Category").run()
                next(x for x in app.radio if x.label=="Weights").set_value("Profit-focused").run()
                assert not app.exception
        next(x for x in app.button if x.label=="Generate AI Insights").click().run()
        assert app.session_state["brief"][2]["source"] == "Rule-based"
        for focus in ai.FOCI[1:]:
            app.selectbox[0].set_value(focus).run()
            next(x for x in app.button if x.label=="Generate AI Insights").click().run()
            assert not app.exception and app.session_state["brief"][1]["focus"] == focus
        app.multiselect[0].select("West").run()
        assert any("Earlier scope" in w.value for w in app.warning)
        app.multiselect[1].select("Furniture").run()
        assert not app.exception
        app.sidebar.radio[0].set_value("Sales Forecasting").run()
        app.multiselect[2].select(2017).run()
        assert any("48 consecutive" in w.value for w in app.warning)
        next(x for x in app.button if x.label=="Reset filters").click().run()
        assert not any(x.value for x in app.multiselect)
        with patch("dashboard.data.query",return_value={"overall":[{"lines":0}]}), patch(
                "dashboard.data.snapshot",return_value=ai.SCOPES):
            app.run()
            assert any("No lines" in w.value for w in app.warning)
        request.assert_not_called()
        train.assert_not_called()
