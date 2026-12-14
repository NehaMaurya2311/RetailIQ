"""Run the pinned Google client against a fully offline HTTP transport."""
import json
from unittest.mock import patch

import httpx2
import pytest

from analysis import ai_insights as ai, llm_providers as providers

MODEL = "gemini-3.5-flash-lite"
PLAN = dict(summary="revenue", observations=["loss_pct"], actions=["loss_pct"],
            limitations=["scope"], references=["loss_pct", "revenue"])


def reply(text, reason="STOP"):
    return {"candidates":[{"finishReason":reason,"content":{"role":"model","parts":[{"text":text}]}}]}


@pytest.fixture
def invoke(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "SECRET_FAKE_KEY")
    monkeypatch.setenv("GEMINI_MODEL", MODEL)
    facts = ai.context({}, {"overall":[dict(revenue=1000, loss_pct=10, customer_id="PRIVATE")],
                            "annual":[]}, {})

    def run(body, status=200):
        sent = []
        def send(client, request, **kwargs):
            sent.append(request)
            if isinstance(body,Exception):
                raise body
            return httpx2.Response(status,json=body,request=request)

        with patch.object(httpx2.Client,"send",send), patch("socket.getaddrinfo",side_effect=AssertionError):
            result = ai.generate(facts, "Gemini")
        assert len(sent) == 1
        return result, sent[0]
    return run


def test_real_sdk_serialization(invoke):
    result, request = invoke(reply(json.dumps(PLAN)))
    assert result["source"] == "Gemini" and result["summary"] == "Revenue: 1,000.00."
    assert result["references"] == PLAN["references"]
    assert request.url.path.endswith("/models/"+MODEL+":generateContent")
    assert request.method == "POST"
    assert b"PRIVATE" not in request.content and b"SECRET_FAKE_KEY" not in request.content
    config = json.loads(request.content)["generationConfig"]
    assert config["responseMimeType"] == "application/json"
    assert config["maxOutputTokens"] == 700 and "temperature" not in config
    assert set(config["responseJsonSchema"]["properties"]["summary"]["enum"]) == {"loss_pct","revenue"}


@pytest.mark.parametrize("status,stage",[(400,"authentication"),(401,"authentication"),
    (403,"permission_denied"),(404,"model_or_endpoint_unavailable"),(429,"quota_or_rate_limit"),
    (503,"service_unavailable")])
def test_api_diagnostics(invoke, caplog, status, stage):
    details = [{"reason":"API_KEY_INVALID"}] if status==400 else []
    result,_ = invoke({"error":{"code":status,"message":"PRIVATE","details":details}},status)
    assert "fallback" in result["source"] and "failure_stage="+stage in caplog.text
    assert "PRIVATE" not in caplog.text and "SECRET_FAKE_KEY" not in caplog.text


@pytest.mark.parametrize("body,stage",[
    (httpx2.ConnectError("PRIVATE"),"network"),
    (httpx2.ReadTimeout("PRIVATE"),"timeout"),
    ({},"no_candidates"),
    ({"promptFeedback":{"blockReason":"SAFETY"}},"blocked"),
    (reply("PRIVATE","MAX_TOKENS"),"token_limit"),
    (reply("PRIVATE","SAFETY"),"generation_incomplete"),
    (reply(""),"empty_response"),
    (reply("PRIVATE"),"json_parsing"),
    (reply('{"unexpected":"PRIVATE"}'),"schema_validation"),
    (reply(json.dumps(dict(PLAN,references=["PRIVATE"]))),"metric_references")])
def test_safe_fallback(invoke, caplog, body, stage):
    result,_ = invoke(body)
    assert "fallback" in result["source"] and "failure_stage="+stage in caplog.text
    assert "PRIVATE" not in caplog.text + str(result)
    assert "SECRET_FAKE_KEY" not in caplog.text + str(result)
    assert result["summary"] == "Revenue: 1,000.00."
