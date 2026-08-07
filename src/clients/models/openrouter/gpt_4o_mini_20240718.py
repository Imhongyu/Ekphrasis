from typing import Any, Dict, List

from src.clients.models.base_model_runtime import BaseModelRuntime
from src.clients.providers.openrouter.client import OpenRouterClient
from src.clients.providers.openrouter.format import extract_text, extract_token_count


class GPT4OMini20240718OpenRouterRuntime(BaseModelRuntime):
    def __init__(self) -> None:
        self._client = OpenRouterClient()

    def chat(self, model_config: Dict[str, Any], messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        return self._client.chat(
            model_id=model_config.get("model_id", ""),
            messages=messages,
            params=model_config.get("params", {}) or {},
        )

    def extract_text(self, response: Dict[str, Any]) -> str:
        return extract_text(response)

    def extract_token_count(self, response: Dict[str, Any], text: str) -> int:
        return extract_token_count(response, text)
