from __future__ import annotations

from typing import Any


def model_to_dict(model: Any) -> dict[str, Any]:
    """Return a dict for Pydantic v1/v2 models and plain dictionaries."""

    if isinstance(model, dict):
        return model
    if hasattr(model, "model_dump"):
        return model.model_dump(mode="json")
    if hasattr(model, "dict"):
        return model.dict()
    return dict(model)

