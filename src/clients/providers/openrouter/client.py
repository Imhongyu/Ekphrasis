import json
import os
import time
from typing import Any, Dict, List, Optional, Union

import requests

from src.clients.providers.openrouter.format import build_headers, build_payload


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


class OpenRouterClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: str = "https://openrouter.ai/api/v1/chat/completions",
        embeddings_url: str = "https://openrouter.ai/api/v1/embeddings",
    ) -> None:
        _load_env_file()
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY", "")
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not set. Add it to .env or environment variables.")
        self.base_url = base_url
        self.embeddings_url = embeddings_url

    def chat(self, model_id: str, messages: List[Dict[str, Any]], params: Dict[str, Any]) -> Dict[str, Any]:
        payload = build_payload(model_id=model_id, messages=messages, params=params or {})
        max_attempts = int(os.environ.get("OPENROUTER_MAX_ATTEMPTS", "8"))
        last_exc: Optional[BaseException] = None
        for attempt in range(max_attempts):
            try:
                timeout_s = float(os.environ.get("OPENROUTER_HTTP_TIMEOUT", "90"))
                response = requests.post(
                    url=self.base_url,
                    headers=build_headers(self.api_key),
                    data=json.dumps(payload),
                    timeout=timeout_s,
                )
                if response.status_code in (429, 502, 503):
                    last_exc = RuntimeError(f"HTTP {response.status_code}")
                    time.sleep(min(90.0, 2.0 * (2**attempt)))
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
                        raise RuntimeError(f"OpenRouter returned non-JSON response: {preview}") from exc
                    time.sleep(min(90.0, 2.0 * (2**attempt)))
                    continue
            except (
                requests.exceptions.SSLError,
                requests.exceptions.ConnectionError,
                requests.exceptions.Timeout,
            ) as exc:
                last_exc = exc
                if attempt + 1 >= max_attempts:
                    raise
                time.sleep(min(90.0, 2.0 * (2**attempt)))
        assert last_exc is not None
        raise last_exc

    def create_embeddings(
        self,
        model_id: str,
        inputs: Union[str, List[str]],
        encoding_format: str = "float",
        **extra: Any,
    ) -> Dict[str, Any]:
        """
        OpenAI-compatible POST /v1/embeddings via OpenRouter.
        Same auth headers as chat (OPENROUTER_API_KEY, optional referer/title).
        """
        payload: Dict[str, Any] = {
            "model": model_id,
            "input": inputs,
            "encoding_format": encoding_format,
        }
        for k, v in extra.items():
            if v is not None:
                payload[k] = v
        timeout_s = float(os.environ.get("OPENROUTER_HTTP_TIMEOUT", "90"))
        response = requests.post(
            url=self.embeddings_url,
            headers=build_headers(self.api_key),
            data=json.dumps(payload),
            timeout=timeout_s,
        )
        response.raise_for_status()
        try:
            return response.json()
        except ValueError as exc:
            preview = response.text[:500].replace("\n", "\\n")
            raise RuntimeError(f"OpenRouter returned non-JSON embedding response: {preview}") from exc
