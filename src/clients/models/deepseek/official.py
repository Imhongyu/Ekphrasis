from typing import Any, Dict, List

from src.clients.models.base_model_runtime import BaseModelRuntime
from src.clients.providers.deepseek import DeepSeekOfficialClient
from src.clients.providers.deepseek.client import extract_text, extract_token_count


class DeepSeekOfficialRuntime(BaseModelRuntime):
    def __init__(self) -> None:
        self._client: DeepSeekOfficialClient | None = None

    def chat(self, model_config: Dict[str, Any], messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        if self._client is None:
            self._client = DeepSeekOfficialClient()
        return self._client.chat(
            model_id=model_config.get("model_id", ""),
            messages=messages,
            params=model_config.get("params", {}) or {},
        )

    def extract_text(self, response: Dict[str, Any]) -> str:
        return extract_text(response)

    def extract_token_count(self, response: Dict[str, Any], text: str) -> int:
        return extract_token_count(response, text)
