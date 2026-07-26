from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Optional


class JsonlMetricsLogger:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._handle: Optional[Any] = self.path.open("a", encoding="utf-8")

    def log(self, event: Mapping[str, Any]) -> None:
        if self._handle is None:
            raise RuntimeError("logger is closed")
        self._handle.write(json.dumps(_jsonable(event), sort_keys=True) + "\n")
        self._handle.flush()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None

    def __enter__(self) -> "JsonlMetricsLogger":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def _jsonable(value: Any) -> Any:
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, Mapping):
        return {key: _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value

