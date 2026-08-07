from abc import ABC, abstractmethod
from typing import Any, Dict, List


class BaseModelRuntime(ABC):
    """Unified runtime contract for a specific model."""

    @abstractmethod
    def chat(self, model_config: Dict[str, Any], messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        raise NotImplementedError

    @abstractmethod
    def extract_text(self, response: Dict[str, Any]) -> str:
        raise NotImplementedError

    @abstractmethod
    def extract_token_count(self, response: Dict[str, Any], text: str) -> int:
        raise NotImplementedError
