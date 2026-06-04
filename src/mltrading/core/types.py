"""プラットフォーム全体で共有する共通型。"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any

import pandas as pd


class Timeframe(str):
    """GMO API が対応する任意の時間足を受け入れるクラス。

    GMO API 対応値: 1min, 5min, 10min, 15min, 30min, 1hour, 4hour, 8hour, 12hour, 1day, 1week, 1month
    """

    _MINUTES_MAP: dict[str, int] = {
        "1min": 1,
        "5min": 5,
        "10min": 10,
        "15min": 15,
        "30min": 30,
        "1hour": 60,
        "4hour": 240,
        "8hour": 480,
        "12hour": 720,
        "1day": 1440,
        "1week": 10080,
        "1month": 43200,
    }

    _PANDAS_FREQ_MAP: dict[str, str] = {
        "1min": "1min",
        "5min": "5min",
        "10min": "10min",
        "15min": "15min",
        "30min": "30min",
        "1hour": "1h",
        "4hour": "4h",
        "8hour": "8h",
        "12hour": "12h",
        "1day": "1D",
        "1week": "1W",
        "1month": "1ME",
    }

    VALID_VALUES: tuple[str, ...] = tuple(_MINUTES_MAP.keys())

    def __new__(cls, value: str) -> "Timeframe":
        if value not in cls._MINUTES_MAP:
            valid = ", ".join(cls._MINUTES_MAP.keys())
            raise ValueError(f"未対応の時間足です: '{value}' (対応: {valid})")
        obj = str.__new__(cls, value)
        return obj

    @property
    def minutes(self) -> int:
        """時間足の長さ（分）。"""
        return self._MINUTES_MAP[self]

    @property
    def pandas_freq(self) -> str:
        """pandas の resample/date_range で使う頻度文字列。"""
        return self._PANDAS_FREQ_MAP[self]

    @property
    def value(self) -> str:
        """文字列値を返す（Enum互換）。"""
        return str(self)

    def __hash__(self) -> int:
        return str.__hash__(self)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return str(self) == other
        return NotImplemented

    def __repr__(self) -> str:
        return f"Timeframe('{self}')"


class Side(int, Enum):
    """ポジションの方向。トリプルバリアのラベルと対応する。"""

    LONG = 1
    SHORT = -1


class Label(int, Enum):
    """トリプルバリアのラベル。"""

    BUY = 1       # 上バリア（利確）に先に到達 = 買い成功方向
    SELL = -1     # 下バリア（損切り側）に先に到達 = 売り成功方向
    NEUTRAL = 0   # 時間バリア = 見送り


class ExitReason(str, Enum):
    """ポジション決済の理由。"""

    TAKE_PROFIT = "take_profit"
    STOP_LOSS = "stop_loss"
    TIME_BARRIER = "time_barrier"


# OHLCV データフレームの標準カラム（index は open_time, UTC tz-aware, 昇順, 一意）
OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
OHLCV_INDEX_NAME = "open_time"


@dataclass(frozen=True)
class Fold:
    """ウォークフォワード検証の1フォールド。

    train_idx は test_idx より厳密に過去であること（Property 4）。
    """

    train_idx: pd.DatetimeIndex
    test_idx: pd.DatetimeIndex


@dataclass(frozen=True)
class Trade:
    """1回の完結した取引（エントリー〜決済）。"""

    entry_time: datetime
    exit_time: datetime
    side: Side
    entry_price: float
    exit_price: float
    size: float
    cost: float
    pnl: float
    exit_reason: ExitReason


@dataclass
class BacktestResult:
    """バックテストの結果。"""

    trades: list[Trade] = field(default_factory=list)
    equity_curve: pd.Series | None = None
    config_snapshot: dict[str, Any] = field(default_factory=dict)
