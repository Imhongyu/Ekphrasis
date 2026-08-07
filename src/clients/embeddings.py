"""
Load embedding_models from config/models.yaml and call OpenRouter /v1/embeddings.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import yaml

from src.clients.providers.openrouter.client import OpenRouterClient


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def load_embedding_models(models_config_path: Union[str, Path]) -> List[Dict[str, Any]]:
    data = _load_yaml(Path(models_config_path))
    return list(data.get("embedding_models") or [])


def resolve_embedding_model(
    models_config_path: Union[str, Path],
    model_name: Optional[str] = None,
) -> Dict[str, Any]:
    models = load_embedding_models(models_config_path)
    if not models:
        raise ValueError("No embedding_models in config (config/models.yaml).")
    if model_name:
        found = next((m for m in models if (m.get("name") or m.get("model_id")) == model_name), None)
        if not found:
            raise ValueError(f"Embedding model not found: {model_name}")
        return found
    return models[0]


def parse_embedding_response(resp: Dict[str, Any]) -> List[List[float]]:
    """Map OpenAI-style embedding response to list of vectors (order by 'index')."""
    rows = sorted(resp.get("data") or [], key=lambda x: int(x.get("index", 0)))
    out: List[List[float]] = []
    for row in rows:
        emb = row.get("embedding")
        if not isinstance(emb, list):
            raise ValueError("Invalid embedding row in API response")
        out.append([float(x) for x in emb])
    return out


def embed_texts(
    texts: List[str],
    models_config_path: Union[str, Path] = "config/models.yaml",
    model_name: Optional[str] = None,
    client: Optional[OpenRouterClient] = None,
) -> List[List[float]]:
    """
    Embed multiple strings. Uses first embedding_models entry from YAML unless model_name is set.
    """
    cfg = resolve_embedding_model(models_config_path, model_name=model_name)
    if (cfg.get("provider") or "").lower() != "openrouter":
        raise ValueError(f"Unsupported embedding provider: {cfg.get('provider')}")
    model_id = cfg.get("model_id") or cfg.get("name")
    if not model_id:
        raise ValueError("embedding model needs model_id")
    params = cfg.get("params") or {}
    encoding_format = str(params.get("encoding_format", "float"))
    extra = {k: v for k, v in params.items() if k != "encoding_format"}

    c = client or OpenRouterClient()
    raw = c.create_embeddings(
        model_id=model_id,
        inputs=texts,
        encoding_format=encoding_format,
        **extra,
    )
    return parse_embedding_response(raw)


def embed_text(
    text: str,
    models_config_path: Union[str, Path] = "config/models.yaml",
    model_name: Optional[str] = None,
    client: Optional[OpenRouterClient] = None,
) -> List[float]:
    return embed_texts([text], models_config_path=models_config_path, model_name=model_name, client=client)[0]
