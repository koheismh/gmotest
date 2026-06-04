"""設定ファイルのロードとマージ。

default.yaml を基準に、実験用YAMLで部分上書き（ディープマージ）する。
Pydantic で検証し、不正設定は分かりやすいエラーで停止する（要件10.3）。
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from mltrading.config.schema import Config

# パッケージからの相対で configs/default.yaml を解決
_DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "default.yaml"


class ConfigError(ValueError):
    """設定の読み込み・検証エラー。"""


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """辞書を再帰的にマージする（override 優先）。"""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise ConfigError(f"設定ファイルが見つかりません: {path}")
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML の解析に失敗しました ({path}): {exc}") from exc
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ConfigError(f"設定ファイルのトップレベルはマッピングである必要があります: {path}")
    return data


def load_config(
    config_path: str | Path | None = None,
    *,
    default_path: str | Path | None = None,
) -> Config:
    """設定をロードして検証済み Config を返す。

    default.yaml をベースに config_path の内容を上書きする。
    config_path が None の場合は default.yaml のみを使う。
    """
    base_path = Path(default_path) if default_path is not None else _DEFAULT_CONFIG_PATH
    merged = _read_yaml(base_path) if base_path.exists() else {}

    if config_path is not None:
        override = _read_yaml(Path(config_path))
        merged = deep_merge(merged, override)

    try:
        return Config.model_validate(merged)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(exc)) from exc


def _format_validation_error(exc: ValidationError) -> str:
    """Pydantic のエラーを読みやすい1メッセージに整形する。"""
    lines = ["設定の検証に失敗しました:"]
    for err in exc.errors():
        loc = ".".join(str(p) for p in err["loc"])
        lines.append(f"  - {loc}: {err['msg']}")
    return "\n".join(lines)
