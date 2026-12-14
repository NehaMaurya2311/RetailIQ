"""Single-request provider adapters. No credentials or clients are cached."""
import os
import re
import ssl

from dotenv import dotenv_values


def setting(name: str) -> str:
    """Prefer environment variables, then local dotenv and Streamlit secrets."""
    value = os.getenv(name) or dotenv_values(".env", interpolate=False).get(name)
    if value:
        return value.strip()
    try:
        import streamlit as st
        return str(st.secrets.get(name, "")).strip()
    except Exception:
        return ""


def model_name(provider: str) -> str:
    """Reject paths and malformed identifiers before displaying configuration."""
    name = setting(provider.upper() + "_MODEL")
    return name if re.fullmatch(r"[a-zA-Z][a-zA-Z0-9._-]{1,79}", name) else ""


class GeminiFailure(Exception):
    """Only internally assigned diagnostic codes may cross the SDK boundary."""


def _reason(exc: Exception, stage: str) -> str:
    """Classify without formatting exceptions, payloads, URLs or headers."""
    from google.genai import errors
    import httpx2

    if isinstance(exc, errors.APIError):
        error = exc.details.get("error", {}) if isinstance(exc.details, dict) else {}
        details = error.get("details") or [] if isinstance(error, dict) else []
        if any(isinstance(d, dict) and d.get("reason") in
               ("API_KEY_INVALID", "API_KEY_EXPIRED") for d in details):
            return "authentication"
        return {400: "request_rejected", 401: "authentication", 403: "permission_denied",
                404: "model_or_endpoint_unavailable", 429: "quota_or_rate_limit",
                503: "service_unavailable", 504: "timeout"}.get(exc.code, "api_error")
    if isinstance(exc, (TimeoutError, httpx2.TimeoutException)):
        return "timeout"
    if isinstance(exc, ssl.SSLError):
        return "tls"
    if isinstance(exc, (ConnectionError, httpx2.TransportError)):
        return "network"
    if isinstance(exc, PermissionError):
        return "local_permission"
    return stage


def request(provider: str, prompt: str, model: str, *, schema: dict | None = None) -> str:
    """Use the generation response itself to check account compatibility."""
    key = setting(provider.upper() + "_API_KEY")
    if not key or not model or provider not in ("OpenAI", "Gemini"):
        raise ValueError("Provider unavailable")
    if provider == "OpenAI":
        from openai import OpenAI
        options = {"temperature": .1} if model.startswith(("gpt-4o", "gpt-4.1")) else {}
        with OpenAI(api_key=key, timeout=25, max_retries=0, base_url="https://api.openai.com/v1") as client:
            return client.responses.create(model=model, input=prompt, store=False,
                max_output_tokens=700, text={"format": {"type": "json_object"}}, **options).output_text
    from google import genai
    from google.genai import types
    stage = "request_configuration"
    try:
        # Use OS trust roots and verified TLS without enabling session-key logging.
        tls = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        tls.load_default_certs()
        http = types.HttpOptions(timeout=25000, retry_options=types.HttpRetryOptions(attempts=1),
                                 client_args={"verify": tls}, async_client_args={"verify": tls, "ssl": tls})
        options = {"temperature": .1} if model.startswith("gemini-2.") else {}
        config = types.GenerateContentConfig(response_mime_type="application/json",
            response_json_schema=schema, max_output_tokens=700, **options)
        stage = "client_initialization"
        with genai.Client(api_key=key, vertexai=False, http_options=http) as client:
            stage = "generation"
            response = client.models.generate_content(model=model, contents=prompt, config=config)
            stage = "response_extraction"
            if not response.candidates:
                raise GeminiFailure("blocked" if response.prompt_feedback else "no_candidates")
            finish = response.candidates[0].finish_reason
            if finish == types.FinishReason.MAX_TOKENS:
                raise GeminiFailure("token_limit")
            if finish != types.FinishReason.STOP:
                raise GeminiFailure("generation_incomplete")
            text = response.text
            if not text or not text.strip():
                raise GeminiFailure("empty_response")
            return text
    except GeminiFailure:
        raise
    except Exception as exc:
        raise GeminiFailure(_reason(exc, stage)) from None
