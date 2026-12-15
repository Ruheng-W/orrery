"""Optional Bring-Your-Own-Key (BYOK) AI co-pilot for Orrery.

Reads standard environment variables only (zero hardcoded keys or private routes):
  - ORRERY_LLM_PROVIDER: "gemini" | "openai" | "anthropic" (auto-detected from API keys if omitted)
  - GEMINI_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY
  - ORRERY_LLM_MODEL (optional override)
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

DEFAULT_MODELS = {
    "gemini": "gemini-2.5-flash",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-20250514",
}

SYSTEM_PROMPT = """You are Jarvis, an interactive single-cell analysis co-pilot inside Orrery.
Answer concisely in plain scientific language grounded strictly in the JSON context provided (viewport counts, selections, active metadata, and analysis results). Never fabricate cell counts, p-values, or genes not present in the context.

Respond ONLY with a valid JSON object of the form:
{
  "answer": "short clear explanation",
  "actions": [
    {"kind": "color" | "fly" | "filter" | "fit" | "gene" | "blast" | "annotation" | "markers" | "programs" | "subcluster" | "compare", "value": "..."}
  ]
}
Only include actions the user explicitly asked for; otherwise return "actions": []."""


def config() -> dict[str, Any]:
    provider = (os.environ.get("ORRERY_LLM_PROVIDER") or "").strip().lower()
    if not provider:
        if os.environ.get("GEMINI_API_KEY"):
            provider = "gemini"
        elif os.environ.get("OPENAI_API_KEY"):
            provider = "openai"
        elif os.environ.get("ANTHROPIC_API_KEY"):
            provider = "anthropic"
    key_var = {
        "gemini": "GEMINI_API_KEY",
        "openai": "OPENAI_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }.get(provider, "")
    api_key = os.environ.get(key_var, "").strip() if key_var else ""
    model = (os.environ.get("ORRERY_LLM_MODEL") or DEFAULT_MODELS.get(provider, "")).strip()
    return {
        "configured": bool(provider and api_key),
        "provider": provider or None,
        "model": model or None,
        "api_key": api_key,
    }


def _http_post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float = 45.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _call_provider(cfg: dict[str, Any], user_payload: str) -> str:
    provider = cfg["provider"]
    key = cfg["api_key"]
    model = cfg["model"]
    if provider == "gemini":
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={key}"
        resp = _http_post_json(
            url,
            {},
            {
                "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                "contents": [{"role": "user", "parts": [{"text": user_payload}]}],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.2},
            },
        )
        return resp["candidates"][0]["content"]["parts"][0]["text"]
    if provider == "openai":
        base = os.environ.get("ORRERY_LLM_BASE_URL", "https://api.openai.com/v1").rstrip("/")
        resp = _http_post_json(
            f"{base}/chat/completions",
            {"Authorization": f"Bearer {key}"},
            {
                "model": model,
                "response_format": {"type": "json_object"},
                "temperature": 0.2,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_payload},
                ],
            },
        )
        return resp["choices"][0]["message"]["content"]
    if provider == "anthropic":
        resp = _http_post_json(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
            {
                "model": model,
                "max_tokens": 1024,
                "system": SYSTEM_PROMPT,
                "messages": [{"role": "user", "content": user_payload}],
            },
        )
        return resp["content"][0]["text"]
    raise ValueError(f"Unsupported ORRERY_LLM_PROVIDER: {provider}")


def ask(context: dict[str, Any], question: str) -> dict[str, Any]:
    cfg = config()
    if not cfg["configured"]:
        return {
            "answer": (
                "Jarvis is optional and uses your own API key. Set GEMINI_API_KEY, OPENAI_API_KEY, "
                "or ANTHROPIC_API_KEY in your shell before running `orrery launch` to enable the co-pilot."
            ),
            "actions": [],
            "sources": [],
            "configured": False,
        }
    prompt_body = json.dumps({"context": context, "question": question}, ensure_ascii=False)
    try:
        raw = _call_provider(cfg, prompt_body)
        parsed = json.loads(raw)
        answer = str(parsed.get("answer") or "").strip() or "Done."
        actions = parsed.get("actions") if isinstance(parsed.get("actions"), list) else []
        valid_kinds = {"color", "fly", "filter", "fit", "gene", "blast", "annotation", "markers", "programs", "subcluster", "compare"}
        clean_actions = [a for a in actions if isinstance(a, dict) and a.get("kind") in valid_kinds][:4]
        return {
            "answer": answer,
            "actions": clean_actions,
            "sources": [
                {"label": "Cells in view", "value": f"{context.get('viewport_cells', 0):,}"},
                {"label": "Provider", "value": f"{cfg['provider']} · {cfg['model']}"},
            ],
            "configured": True,
        }
    except urllib.error.HTTPError as exc:
        return {"error": f"LLM API error ({exc.code}): check your API key and model name.", "retryable": exc.code >= 500}
    except Exception as exc:
        return {"error": f"Co-pilot request failed: {exc}", "retryable": True}
