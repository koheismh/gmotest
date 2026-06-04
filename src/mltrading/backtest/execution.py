"""約定モデルと取引コスト。

- 約定は「シグナルが出た足の次の足の始値」で行う（Property 1 / 要件7.1）。
- コスト = Taker手数料 + スリッページ（エントリー・決済の両方）
  + レバレッジ建玉手数料（保有日数換算）（Property 7 / 要件7.2）。
"""

from __future__ import annotations

from dataclasses import dataclass

from mltrading.core.types import Side


@dataclass
class CostModel:
    """取引コストのパラメータ。"""

    taker_fee_rate: float = 0.0009
    slippage_rate: float = 0.0005
    leverage_fee_daily: float = 0.0004

    def entry_fill_price(self, side: Side, next_open: float) -> float:
        """エントリー約定価格（スリッページを不利方向に加味）。"""
        if side == Side.LONG:
            return next_open * (1 + self.slippage_rate)
        return next_open * (1 - self.slippage_rate)

    def exit_fill_price(self, side: Side, raw_exit_price: float) -> float:
        """決済約定価格（スリッページを不利方向に加味）。

        ロング決済は売り→不利は下方向、ショート決済は買い→不利は上方向。
        """
        if side == Side.LONG:
            return raw_exit_price * (1 - self.slippage_rate)
        return raw_exit_price * (1 + self.slippage_rate)

    def fee(self, price: float, size: float) -> float:
        """片道のTaker手数料（約定代金 × 手数料率）。"""
        return abs(price * size) * self.taker_fee_rate

    def holding_fee(self, entry_price: float, size: float, holding_days: float) -> float:
        """レバレッジ建玉のロールオーバー手数料（保有日数換算）。"""
        return abs(entry_price * size) * self.leverage_fee_daily * holding_days


def compute_pnl(
    *,
    side: Side,
    entry_fill: float,
    exit_fill: float,
    size: float,
    cost: float,
) -> float:
    """コスト控除後の損益を計算する。

    ロング: (exit - entry) * size、ショート: (entry - exit) * size。
    """
    if side == Side.LONG:
        gross = (exit_fill - entry_fill) * size
    else:
        gross = (entry_fill - exit_fill) * size
    return gross - cost
