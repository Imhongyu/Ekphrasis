from typing import Any, Dict, List

from src.clients.model_registry import build_runtime_map, get_model_catalog
from src.clients.models import BaseModelRuntime


class LLMGateway:
    """
    Unified interface for downstream pipeline.
    Routes by model name to model-specific runtime files.
    Runner code should only call this gateway.
    """

    def __init__(self) -> None:
        self._model_runtimes: Dict[str, BaseModelRuntime] = build_runtime_map()

    def chat(self, model_config: Dict[str, Any], messages: List[Dict[str, Any]]) -> Dict[str, Any]:
        runtime = self._get_runtime(model_config)
        return runtime.chat(model_config=model_config, messages=messages)

    def supports_model(self, model_config: Dict[str, Any]) -> bool:
        model_name = model_config.get("name", "")
        return model_name in self._model_runtimes

    def list_supported_models(self) -> List[Dict[str, Any]]:
        return get_model_catalog()

    def extract_text(self, model_config: Dict[str, Any], response: Dict[str, Any]) -> str:
        runtime = self._get_runtime(model_config)
        return runtime.extract_text(response)

    def extract_token_count(self, model_config: Dict[str, Any], response: Dict[str, Any], text: str) -> int:
        runtime = self._get_runtime(model_config)
        return runtime.extract_token_count(response, text)

    def _get_runtime(self, model_config: Dict[str, Any]) -> BaseModelRuntime:
        model_name = model_config.get("name", "")
        runtime = self._model_runtimes.get(model_name)
        if runtime is None:
            raise ValueError(
                f"No runtime registered for model '{model_name}'. "
                f"Add a dedicated runtime file under src/clients/models."
            )
        return runtime
