import json
import os
import time
from typing import Any, Dict, List, Optional

import requests


def _load_env_file(env_path: str = ".env") -> None:
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.strip()
            value = value.strip().strip('"').strip("'")
            if key and key not in os.environ:
                os.environ[key] = value


def _headers(api_key: str) -> Dict[str, str]:
    return {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }


def _payload(model_id: str, messages: List[Dict[str, Any]], params: Dict[str, Any]) -> Dict[str, Any]:
    params = params or {}
    payload: Dict[str, Any] = {
        "model": model_id,
        "messages": messages,
    }
    for key, value in params.items():
        if key in {"reasoning", "extra_body"}:
            continue
        payload[key] = value

    reasoning = params.get("reasoning") or {}
    if isinstance(reasoning, dict) and reasoning.get("enabled"):
        payload.setdefault("thinking", {"type": "enabled"})
    extra_body = params.get("extra_body") or {}
    if isinstance(extra_body, dict):
        payload.update(extra_body)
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


class DeepSeekOfficialClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.deepseek.com/chat/completions",
    ) -> None:
        _load_env_file()
        self.api_key = api_key or os.environ.get("DEEPSEEK_API_KEY", "")
        if not self.api_key:
            raise ValueError("DEEPSEEK_API_KEY is not set. Add it to .env or environment variables.")
        self.base_url = base_url

    def chat(self, model_id: str, messages: List[Dict[str, Any]], params: Dict[str, Any]) -> Dict[str, Any]:
        payload = _payload(model_id=model_id, messages=messages, params=params or {})
        max_attempts = int(os.environ.get("DEEPSEEK_MAX_ATTEMPTS", "2"))
        timeout_s = float(os.environ.get("DEEPSEEK_HTTP_TIMEOUT", "20"))
        last_exc: Optional[BaseException] = None
        for attempt in range(max_attempts):
            try:
                response = requests.post(
                    url=self.base_url,
                    headers=_headers(self.api_key),
                    data=json.dumps(payload),
                    timeout=timeout_s,
                )
                if response.status_code in (408, 409, 425, 429, 500, 502, 503, 504):
                    last_exc = RuntimeError(f"HTTP {response.status_code}; response={response.text[:500]}")
                    time.sleep(min(60.0, 1.0 * (2**attempt)))
                    continue
                try:
                    response.raise_for_status()
                except requests.HTTPError as exc:
                    raise requests.HTTPError(f"{exc}; response={response.text}") from exc
                try:
                    return response.json()
                except ValueError as exc:
                    last_exc = exc
                    if attempt + 1 >= max_attempts:
                        preview = response.text[:500].replace("\n", "\\n")
                        raise RuntimeError(f"DeepSeek returned non-JSON response: {preview}") from exc
                    time.sleep(min(60.0, 1.0 * (2**attempt)))
                    continue
            except (
                requests.exceptions.SSLError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
            ) as exc:
                last_exc = exc
                if attempt + 1 >= max_attempts:
                    raise
                time.sleep(min(60.0, 1.0 * (2**attempt)))
        assert last_exc is not None
        raise last_exc
