"""設定スキーマ（Pydantic v2）。"""

from __future__ import annotations

import os
import re
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BundleConfig(_Strict):
    """成果物バンドルの設定。"""

    path: str = "../artifacts/BTC_JPY_lightgbm_20260603"
    signal_threshold: float = Field(default=0.5, ge=0.0, le=1.0)


class FeedConfig(_Strict):
    """データフィードの設定。"""

    symbol: str = "BTC_JPY"
    base_timeframe: str = "15min"
    context_timeframes: list[str] = Field(default_factory=lambda: ["1hour"])
    poll_interval_sec: int = Field(default=60, gt=0)
    warmup_bars: int = Field(default=100, gt=0)


class OrderConfig(_Strict):
    """発注モジュールの設定。"""

    mode: str = Field(default="mock", pattern="^(mock|live)$")
    position_size: float = Field(default=0.01, gt=0)
    max_positions: int = Field(default=1, gt=0)
    taker_fee_rate: float = Field(default=0.0009, ge=0.0)


class GmoConfig(_Strict):
    """GMO Private API の認証情報。"""

    api_key: str = ""
    api_secret: str = ""


class DashboardConfig(_Strict):
    """ダッシュボード設定。"""

    state_file: str = "./state/trader_state.json"
    port: int = Field(default=8501, gt=0)


class TradingConfig(_Strict):
    """ルート設定。"""

    bundle: BundleConfig = Field(default_factory=BundleConfig)
    feed: FeedConfig = Field(default_factory=FeedConfig)
    order: OrderConfig = Field(default_factory=OrderConfig)
    gmo: GmoConfig = Field(default_factory=GmoConfig)
    dashboard: DashboardConfig = Field(default_factory=DashboardConfig)


def _resolve_env_vars(text: str) -> str:
    """${VAR:-default} 形式の環境変数を解決する。

    デフォルト値が空の場合は空文字列を返す。
    """

    def _replace(m: re.Match) -> str:
        var_name = m.group(1)
        default = m.group(2) if m.group(2) is not None else ""
        return os.environ.get(var_name, default)

    return re.sub(r"\$\{([^:}]+)(?::-([^}]*)?)?\}", _replace, text)


def load_config(path: str | Path) -> TradingConfig:
    """YAML設定ファイルを読み込み、環境変数を展開して検証する。"""
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    resolved = _resolve_env_vars(raw)
    data = yaml.safe_load(resolved) or {}
    return TradingConfig(**data)
