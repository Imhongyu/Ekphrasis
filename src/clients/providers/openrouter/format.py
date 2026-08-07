import os
from typing import Any, Dict, List


def build_headers(api_key: str) -> Dict[str, str]:
    headers: Dict[str, str] = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    if os.environ.get("OPENROUTER_SITE_URL"):
        headers["HTTP-Referer"] = os.environ["OPENROUTER_SITE_URL"]
    if os.environ.get("OPENROUTER_SITE_NAME"):
        headers["X-OpenRouter-Title"] = os.environ["OPENROUTER_SITE_NAME"]
    return headers


def build_payload(
    model_id: str,
    messages: List[Dict[str, Any]],
    params: Dict[str, Any],
) -> Dict[str, Any]:
    params = params or {}
    reasoning_enabled = (params.get("reasoning") or {}).get("enabled", True)
    extra_params = {k: v for k, v in params.items() if k != "reasoning"}
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": messages,
        "reasoning": {"enabled": reasoning_enabled},
    }
    payload.update(extra_params)
    return payload


def extract_text(resp: Dict[str, Any]) -> str:
    msg = (((resp.get("choices") or [{}])[0]).get("message") or {})
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [p.get("text", "") for p in content if isinstance(p, dict)]
        return "\n".join([p for p in parts if p])
    return ""


def extract_token_count(resp: Dict[str, Any], fallback_text: str) -> int:
    usage = resp.get("usage") or {}
    total_tokens = usage.get("total_tokens")
    if isinstance(total_tokens, int):
        return total_tokens
    return len(fallback_text.split())
