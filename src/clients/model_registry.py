from typing import Any, Dict, List, Type

from src.clients.models.base_model_runtime import BaseModelRuntime
from src.clients.models.deepseek import DeepSeekOfficialRuntime
from src.clients.models.openrouter.gpt_4o_mini_20240718 import GPT4OMini20240718OpenRouterRuntime
from src.clients.models.openrouter.gpt_5_4 import GPT54OpenRouterRuntime
from src.clients.models.openrouter.gpt_5_4_mini import GPT54MiniOpenRouterRuntime
from src.clients.models.openrouter.qwen3_8b import Qwen3_8bOpenRouterRuntime
from src.clients.models.poe import PoeResponsesRuntime


MODEL_RUNTIME_LIST: List[Dict[str, Any]] = [
    {
        "index": 1,
        "provider": "poe",
        "model_name": "gpt-5.4-mini-openrouter",
        "key": "poe:gpt-5.4-mini",
        "runtime_class": PoeResponsesRuntime,
    },
    {
        "index": 2,
        "provider": "poe",
        "model_name": "claude-sonnet-4.6-openrouter",
        "key": "poe:claude-sonnet-4.6",
        "runtime_class": PoeResponsesRuntime,
    },
    {
        "index": 3,
        "provider": "poe",
        "model_name": "gpt-5.4-openrouter",
        "key": "poe:gpt-5.4",
        "runtime_class": PoeResponsesRuntime,
    },
    {
        "index": 4,
        "provider": "openrouter",
        "model_name": "gpt-4o-mini-20240718-openrouter",
        "key": "openrouter:gpt-4o-mini-20240718-openrouter",
        "runtime_class": GPT4OMini20240718OpenRouterRuntime,
    },
    {
        "index": 5,
        "provider": "openrouter",
        "model_name": "llama-3.1-8b-instruct-openrouter",
        "key": "openrouter:llama-3.1-8b-instruct-openrouter",
        "runtime_class": GPT54OpenRouterRuntime,
    },
    {
        "index": 6,
        "provider": "openrouter",
        "model_name": "gpt-4o-2024-08-06-openrouter",
        "key": "openrouter:gpt-4o-2024-08-06-openrouter",
        "runtime_class": GPT54OpenRouterRuntime,
    },
    {
        "index": 7,
        "provider": "openrouter",
        "model_name": "qwen3-8b-openrouter",
        "key": "openrouter:qwen3-8b-openrouter",
        "runtime_class": Qwen3_8bOpenRouterRuntime,
    },
    {
        "index": 8,
        "provider": "openrouter",
        "model_name": "gpt-5.4-nano-openrouter",
        "key": "openrouter:gpt-5.4-nano-openrouter",
        "runtime_class": GPT54OpenRouterRuntime,
    },
    {
        "index": 9,
        "provider": "deepseek",
        "model_name": "deepseek-v4-flash-openrouter",
        "key": "deepseek:deepseek-v4-flash-openrouter",
        "runtime_class": DeepSeekOfficialRuntime,
    },
    {
        "index": 10,
        "provider": "openrouter",
        "model_name": "gpt-5.5-openrouter",
        "key": "openrouter:gpt-5.5-openrouter",
        "runtime_class": GPT54OpenRouterRuntime,
    },
    {
        "index": 11,
        "provider": "poe",
        "model_name": "claude-opus-4.7-openrouter",
        "key": "poe:claude-opus-4.7",
        "runtime_class": PoeResponsesRuntime,
    },
    {
        "index": 12,
        "provider": "poe",
        "model_name": "gemini-3.1-pro-preview-openrouter",
        "key": "poe:gemini-3.1-pro",
        "runtime_class": PoeResponsesRuntime,
    },
    {
        "index": 13,
        "provider": "openrouter",
        "model_name": "grok-4.3-openrouter",
        "key": "openrouter:grok-4.3-openrouter",
        "runtime_class": GPT54OpenRouterRuntime,
    },
    {
        "index": 14,
        "provider": "deepseek",
        "model_name": "deepseek-v4-pro-openrouter",
        "key": "deepseek:deepseek-v4-pro-openrouter",
        "runtime_class": DeepSeekOfficialRuntime,
    },
    {
        "index": 15,
        "provider": "openrouter",
        "model_name": "qwen3.6-max-preview-openrouter",
        "key": "openrouter:qwen3.6-max-preview-openrouter",
        "runtime_class": GPT54OpenRouterRuntime,
    },
    {
        "index": 16,
        "provider": "openrouter",
        "model_name": "glm-5.1-openrouter",
        "key": "openrouter:glm-5.1-openrouter",
        "runtime_class": GPT54OpenRouterRuntime,
    },
    {
        "index": 17,
        "provider": "openrouter",
        "model_name": "kimi-k2.6-openrouter",
        "key": "openrouter:kimi-k2.6-openrouter",
        "runtime_class": GPT54OpenRouterRuntime,
    },
    {
        "index": 18,
        "provider": "openrouter",
        "model_name": "llama-4-maverick-openrouter",
        "key": "openrouter:llama-4-maverick-openrouter",
        "runtime_class": GPT54OpenRouterRuntime,
    },
    {
        "index": 19,
        "provider": "openrouter",
        "model_name": "minimax-m2.7-openrouter",
        "key": "openrouter:minimax-m2.7-openrouter",
        "runtime_class": GPT54OpenRouterRuntime,
    },
    {
        "index": 20,
        "provider": "openrouter",
        "model_name": "deepseek-r1-openrouter",
        "key": "openrouter:deepseek-r1-openrouter",
        "runtime_class": GPT54OpenRouterRuntime,
    },
    {
        "index": 21,
        "provider": "openrouter",
        "model_name": "o3-openrouter",
        "key": "openrouter:o3-openrouter",
        "runtime_class": GPT54OpenRouterRuntime,
    },
    {
        "index": 22,
        "provider": "openrouter",
        "model_name": "phi-4-openrouter",
        "key": "openrouter:phi-4-openrouter",
        "runtime_class": GPT54OpenRouterRuntime,
    },
    {
        "index": 23,
        "provider": "deepseek",
        "model_name": "deepseek-v4-flash-official",
        "key": "deepseek:deepseek-v4-flash",
        "runtime_class": DeepSeekOfficialRuntime,
    },
    {
        "index": 24,
        "provider": "deepseek",
        "model_name": "deepseek-v4-pro-official",
        "key": "deepseek:deepseek-v4-pro",
        "runtime_class": DeepSeekOfficialRuntime,
    },
]


def build_runtime_map() -> Dict[str, BaseModelRuntime]:
    runtime_map: Dict[str, BaseModelRuntime] = {}
    for item in MODEL_RUNTIME_LIST:
        runtime_class: Type[BaseModelRuntime] = item["runtime_class"]
        runtime_map[item["model_name"]] = runtime_class()
    return runtime_map


def get_model_catalog() -> List[Dict[str, Any]]:
    return [
        {
            "index": item["index"],
            "provider": item["provider"],
            "model_name": item["model_name"],
            "key": item["key"],
        }
        for item in MODEL_RUNTIME_LIST
    ]
