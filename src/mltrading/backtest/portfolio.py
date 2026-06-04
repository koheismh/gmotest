"""ポジション・建玉管理。

- ロング/ショート両建て対応。
- max_concurrent_positions を尊重し、空き枠がなければ新規シグナルは見送り。
- 保有中の同方向シグナルはピラミッディング禁止で無視（Property 6 / 要件7.4, 7.6）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime

from mltrading.core.types import ExitReason, Side


@dataclass
class OpenPosition:
    """保有中ポジション。"""

    side: Side
    entry_time: datetime
    entry_fill: float
    size: float
    upper_barrier: float
    lower_barrier: float
    time_barrier_index: int  # 決済期限となるバーの整数index
    # トレーリングストップ用
    trailing_stop_enabled: bool = False
    trailing_stop_distance: float = 0.0  # ATR倍率でのトレーリング幅
    highest_since_entry: float = 0.0  # ロング: エントリー後の最高値
    lowest_since_entry: float = float("inf")  # ショート: エントリー後の最安値

    @property
    def trailing_stop_price(self) -> float | None:
        """現在のトレーリングストップ価格。無効なら None。"""
        if not self.trailing_stop_enabled:
            return None
        if self.side == Side.LONG:
            return self.highest_since_entry - self.trailing_stop_distance
        return self.lowest_since_entry + self.trailing_stop_distance

    def update_trailing(self, bar_high: float, bar_low: float) -> None:
        """当該足の高値/安値でトレーリング情報を更新する。"""
        if not self.trailing_stop_enabled:
            return
        if self.side == Side.LONG:
            self.highest_since_entry = max(self.highest_since_entry, bar_high)
        else:
            self.lowest_since_entry = min(self.lowest_since_entry, bar_low)


@dataclass
class Portfolio:
    """建玉の集合を管理する。"""

    max_concurrent_positions: int = 1
    allow_long: bool = True
    allow_short: bool = True
    positions: list[OpenPosition] = field(default_factory=list)

    def has_capacity(self) -> bool:
        return len(self.positions) < self.max_concurrent_positions

    def has_same_direction(self, side: Side) -> bool:
        """同方向の保有があるか（ピラミッディング判定用）。"""
        return any(p.side == side for p in self.positions)

    def can_open(self, side: Side) -> bool:
        """新規エントリー可能か判定する。

        - 方向が許可されている
        - 空き枠がある
        - 同方向の保有がない（ピラミッディング禁止）
        """
        if side == Side.LONG and not self.allow_long:
            return False
        if side == Side.SHORT and not self.allow_short:
            return False
        if not self.has_capacity():
            return False
        if self.has_same_direction(side):
            return False
        return True

    def open(self, position: OpenPosition) -> None:
        self.positions.append(position)

    def close(self, position: OpenPosition) -> None:
        self.positions.remove(position)


def check_barrier(
    position: OpenPosition, *, bar_high: float, bar_low: float, bar_index: int
) -> tuple[ExitReason, float] | None:
    """ポジションがバリアに到達したか判定し、(理由, 決済価格) を返す。

    到達していなければ None。両バリア同時到達は保守的に損切り側を採用。
    時間バリアは bar_index が期限以上で発火。
    トレーリングストップはバリア判定の前に更新し、発火判定する。
    """
    # トレーリングストップの更新と判定
    position.update_trailing(bar_high, bar_low)
    ts_price = position.trailing_stop_price
    if ts_price is not None:
        if position.side == Side.LONG and bar_low <= ts_price:
            return ExitReason.STOP_LOSS, ts_price
        if position.side == Side.SHORT and bar_high >= ts_price:
            return ExitReason.STOP_LOSS, ts_price

    hit_upper = bar_high >= position.upper_barrier
    hit_lower = bar_low <= position.lower_barrier

    if hit_upper and hit_lower:
        # 保守的: 損切り側
        if position.side == Side.LONG:
            return ExitReason.STOP_LOSS, position.lower_barrier
        return ExitReason.TAKE_PROFIT, position.lower_barrier

    if position.side == Side.LONG:
        if hit_upper:
            return ExitReason.TAKE_PROFIT, position.upper_barrier
        if hit_lower:
            return ExitReason.STOP_LOSS, position.lower_barrier
    else:  # SHORT: 下バリアが利確、上バリアが損切り
        if hit_lower:
            return ExitReason.TAKE_PROFIT, position.lower_barrier
        if hit_upper:
            return ExitReason.STOP_LOSS, position.upper_barrier

    if bar_index >= position.time_barrier_index:
        return ExitReason.TIME_BARRIER, None  # 価格は呼び出し側で当該足のcloseを使う

    return None
