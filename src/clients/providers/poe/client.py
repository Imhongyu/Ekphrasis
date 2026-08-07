import os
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


def _content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict):
                text = part.get("text") or part.get("content") or ""
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _messages_to_input(messages: List[Dict[str, Any]]) -> str:
    chunks: List[str] = []
    for message in messages:
        role = str(message.get("role") or "user").upper()
        text = _content_to_text(message.get("content")).strip()
        if not text:
            continue
        chunks.append(f"{role}:\n{text}")
    return "\n\n".join(chunks)


def _extract_output_text(raw: Dict[str, Any]) -> str:
    if isinstance(raw.get("output_text"), str):
        return str(raw["output_text"])
    parts: List[str] = []
    for item in raw.get("output") or []:
        if not isinstance(item, dict):
            continue
        for content in item.get("content") or []:
            if isinstance(content, dict) and content.get("type") == "output_text":
                text = content.get("text")
                if text:
                    parts.append(str(text))
    return "\n".join(parts)


def _response_to_dict(raw: Dict[str, Any], model_id: str) -> Dict[str, Any]:
    output_text = _extract_output_text(raw)
    return {
        "id": raw.get("id"),
        "object": raw.get("object", "poe.responses"),
        "model": raw.get("model", model_id),
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": output_text,
                },
                "finish_reason": raw.get("status"),
            }
        ],
        "usage": raw.get("usage") or {},
        "poe_response": raw,
    }


class PoeResponsesClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://api.poe.com/v1",
    ) -> None:
        _load_env_file()
        self.api_key = api_key or os.environ.get("POE_API_KEY", "")
        if not self.api_key:
            raise ValueError("POE_API_KEY is not set. Add it to .env or environment variables.")
        self.base_url = base_url.rstrip("/")

    def chat(self, model_id: str, messages: List[Dict[str, Any]], params: Dict[str, Any]) -> Dict[str, Any]:
        params = params or {}
        request: Dict[str, Any] = {
            "model": model_id,
            "input": _messages_to_input(messages),
        }
        if params.get("temperature") is not None:
            request["temperature"] = params["temperature"]
        if params.get("top_p") is not None:
            request["top_p"] = params["top_p"]
        max_tokens = params.get("max_output_tokens", params.get("max_tokens"))
        if max_tokens is not None:
            request["max_output_tokens"] = int(max_tokens)

        response = requests.post(
            f"{self.base_url}/responses",
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json=request,
            timeout=float(os.environ.get("POE_HTTP_TIMEOUT", "120")),
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as exc:
            raise requests.HTTPError(f"{exc}; response={response.text}") from exc
        try:
            raw = response.json()
        except ValueError as exc:
            preview = response.text[:500].replace("\n", "\\n")
            raise RuntimeError(f"Poe returned non-JSON response: {preview}") from exc
        return _response_to_dict(raw, model_id)


def extract_text(resp: Dict[str, Any]) -> str:
    msg = (((resp.get("choices") or [{}])[0]).get("message") or {})
    content = msg.get("content")
    if isinstance(content, str):
        return content
    return ""


def extract_token_count(resp: Dict[str, Any], fallback_text: str) -> int:
    usage = resp.get("usage") or {}
    total_tokens = usage.get("total_tokens")
    if isinstance(total_tokens, int):
        return total_tokens
    input_tokens = usage.get("input_tokens")
    output_tokens = usage.get("output_tokens")
    if isinstance(input_tokens, int) and isinstance(output_tokens, int):
        return input_tokens + output_tokens
    return len(fallback_text.split())
