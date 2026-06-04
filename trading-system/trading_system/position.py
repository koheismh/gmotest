"""ポジション管理。

現在のオープンポジションとPnL計算を行う。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from mltrading.core.logging import get_logger

from trading_system.order_manager import Order, OrderSide

logger = get_logger("position")


@dataclass
class Position:
    """オープンポジション。"""

    position_id: str
    symbol: str
    side: OrderSide             # BUY = ロング, SELL = ショート
    size: float
    entry_price: float
    entry_time: datetime
    entry_order_id: str

    @property
    def is_long(self) -> bool:
        return self.side == OrderSide.BUY

    def unrealized_pnl(self, current_price: float) -> float:
        """未実現損益（手数料除く）。"""
        if self.is_long:
            return (current_price - self.entry_price) * self.size
        else:
            return (self.entry_price - current_price) * self.size

    def unrealized_pnl_pct(self, current_price: float) -> float:
        """未実現損益率。"""
        if self.entry_price == 0:
            return 0.0
        if self.is_long:
            return (current_price - self.entry_price) / self.entry_price
        else:
            return (self.entry_price - current_price) / self.entry_price

    def to_dict(self) -> dict:
        return {
            "position_id": self.position_id,
            "symbol": self.symbol,
            "side": self.side.value,
            "size": self.size,
            "entry_price": self.entry_price,
            "entry_time": self.entry_time.isoformat(),
            "entry_order_id": self.entry_order_id,
        }


@dataclass
class ClosedTrade:
    """決済済みトレード。"""

    position_id: str
    symbol: str
    side: OrderSide
    size: float
    entry_price: float
    entry_time: datetime
    exit_price: float
    exit_time: datetime
    pnl: float
    fee: float

    def to_dict(self) -> dict:
        return {
            "position_id": self.position_id,
            "symbol": self.symbol,
            "side": self.side.value,
            "size": self.size,
            "entry_price": self.entry_price,
            "entry_time": self.entry_time.isoformat(),
            "exit_price": self.exit_price,
            "exit_time": self.exit_time.isoformat(),
            "pnl": self.pnl,
            "fee": self.fee,
        }


@dataclass
class PositionManager:
    """ポジションの開閉と履歴管理。"""

    max_positions: int = 1
    taker_fee_rate: float = 0.0009
    _open_positions: list[Position] = field(default_factory=list)
    _closed_trades: list[ClosedTrade] = field(default_factory=list)
    _cumulative_pnl: float = 0.0

    @property
    def open_positions(self) -> list[Position]:
        return list(self._open_positions)

    @property
    def closed_trades(self) -> list[ClosedTrade]:
        return list(self._closed_trades)

    @property
    def cumulative_pnl(self) -> float:
        return self._cumulative_pnl

    @property
    def has_capacity(self) -> bool:
        """新規ポジションを建てる余地があるか。"""
        return len(self._open_positions) < self.max_positions

    def has_position(self, side: OrderSide | None = None) -> bool:
        """指定方向（または任意方向）のポジションがあるか。"""
        if side is None:
            return len(self._open_positions) > 0
        return any(p.side == side for p in self._open_positions)

    def open_position(self, order: Order) -> Position | None:
        """約定済み注文からポジションをオープンする。"""
        if not self.has_capacity:
            logger.warning("最大ポジション数に達しているため新規建てできません")
            return None
        if order.filled_price is None:
            logger.warning("未約定の注文からポジションを建てられません")
            return None

        pos = Position(
            position_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            size=order.size,
            entry_price=order.filled_price,
            entry_time=order.filled_at or datetime.now(tz=timezone.utc),
            entry_order_id=order.order_id,
        )
        self._open_positions.append(pos)
        logger.info(
            "ポジションオープン",
            extra={
                "position_id": pos.position_id,
                "side": pos.side.value,
                "entry_price": pos.entry_price,
                "size": pos.size,
            },
        )
        return pos

    def close_position(self, position_id: str, exit_order: Order) -> ClosedTrade | None:
        """ポジションを決済する。"""
        pos = next((p for p in self._open_positions if p.position_id == position_id), None)
        if pos is None:
            logger.warning("該当ポジションが見つかりません", extra={"position_id": position_id})
            return None
        if exit_order.filled_price is None:
            return None

        exit_price = exit_order.filled_price
        exit_time = exit_order.filled_at or datetime.now(tz=timezone.utc)

        # PnL計算
        if pos.is_long:
            raw_pnl = (exit_price - pos.entry_price) * pos.size
        else:
            raw_pnl = (pos.entry_price - exit_price) * pos.size

        # 手数料（エントリー + エグジット）
        fee = (pos.entry_price * pos.size + exit_price * pos.size) * self.taker_fee_rate
        net_pnl = raw_pnl - fee

        trade = ClosedTrade(
            position_id=pos.position_id,
            symbol=pos.symbol,
            side=pos.side,
            size=pos.size,
            entry_price=pos.entry_price,
            entry_time=pos.entry_time,
            exit_price=exit_price,
            exit_time=exit_time,
            pnl=net_pnl,
            fee=fee,
        )
        self._open_positions.remove(pos)
        self._closed_trades.append(trade)
        self._cumulative_pnl += net_pnl

        logger.info(
            "ポジションクローズ",
            extra={
                "position_id": pos.position_id,
                "pnl": f"{net_pnl:.0f}",
                "fee": f"{fee:.0f}",
            },
        )
        return trade

    def to_dict(self) -> dict:
        """状態を辞書にシリアライズする。"""
        return {
            "open_positions": [p.to_dict() for p in self._open_positions],
            "closed_trades": [t.to_dict() for t in self._closed_trades],
            "cumulative_pnl": self._cumulative_pnl,
        }
