"""YAML configuration loading with attribute access and CLI overrides."""

from __future__ import annotations

import copy
import json
import os
from typing import Any, Iterable, Mapping

import yaml


class Config(dict):
    """A dict that also supports attribute access and dotted get/set.

    ``cfg.train.lr`` and ``cfg["train"]["lr"]`` are equivalent; ``cfg.get_path(
    "train.lr")`` walks the tree.  Nested mappings are converted on assignment so
    the whole tree behaves uniformly.
    """

    def __init__(self, mapping: Mapping[str, Any] | None = None):
        super().__init__()
        for key, value in (mapping or {}).items():
            self[key] = value

    def __setitem__(self, key: str, value: Any) -> None:
        if isinstance(value, Mapping) and not isinstance(value, Config):
            value = Config(value)
        elif isinstance(value, list):
            value = [Config(v) if isinstance(v, Mapping) else v for v in value]
        super().__setitem__(key, value)

    def __getattr__(self, key: str) -> Any:
        try:
            return self[key]
        except KeyError as exc:  # pragma: no cover - attribute protocol
            raise AttributeError(key) from exc

    def __setattr__(self, key: str, value: Any) -> None:
        self[key] = value

    # -- dotted access --------------------------------------------------
    def get_path(self, path: str, default: Any = None) -> Any:
        node: Any = self
        for part in path.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def set_path(self, path: str, value: Any) -> None:
        parts = path.split(".")
        node: Any = self
        for part in parts[:-1]:
            if part not in node or not isinstance(node[part], Mapping):
                node[part] = Config()
            node = node[part]
        node[parts[-1]] = value

    def to_dict(self) -> dict:
        out: dict = {}
        for key, value in self.items():
            if isinstance(value, Config):
                out[key] = value.to_dict()
            elif isinstance(value, list):
                out[key] = [v.to_dict() if isinstance(v, Config) else v for v in value]
            else:
                out[key] = value
        return out

    def copy(self) -> "Config":  # type: ignore[override]
        return Config(copy.deepcopy(self.to_dict()))

    def dump(self, path: str | os.PathLike) -> None:
        with open(path, "w", encoding="utf-8") as handle:
            yaml.safe_dump(self.to_dict(), handle, sort_keys=False, default_flow_style=False)

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return json.dumps(self.to_dict(), indent=2, default=str)


def _coerce(text: str) -> Any:
    """Parse a CLI override value with YAML rules (ints, floats, bools, lists).

    YAML 1.1 does not recognise ``1e-3`` as a float (it needs ``1.0e-3``), which is
    exactly how people type learning rates on a command line, so numbers are tried
    explicitly first.
    """
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError:
        return text


def load_config(path: str | os.PathLike, overrides: Iterable[str] | None = None) -> Config:
    """Load ``path`` and apply ``key=value`` overrides (dotted keys supported)."""
    with open(path, "r", encoding="utf-8") as handle:
        cfg = Config(yaml.safe_load(handle) or {})
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got: {item!r}")
        key, _, value = item.partition("=")
        cfg.set_path(key.strip(), _coerce(value.strip()))
    return cfg
