"""発注モジュール（モック / 将来ライブ対応）。

現時点ではログ出力のみ。将来 GMO Private API を接続する際に
LiveOrderExecutor を実装すれば発注が実際に行われる設計。
"""

from __future__ import annotations

import hashlib
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum

from mltrading.core.logging import get_logger

from trading_system.config import GmoConfig, OrderConfig

logger = get_logger("order-manager")


class OrderSide(str, Enum):
    BUY = "BUY"
    SELL = "SELL"


class OrderStatus(str, Enum):
    PENDING = "PENDING"
    FILLED = "FILLED"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"


@dataclass
class Order:
    """注文。"""

    order_id: str
    symbol: str
    side: OrderSide
    size: float
    price: float | None = None  # 成行なら None
    status: OrderStatus = OrderStatus.PENDING
    created_at: datetime = field(default_factory=lambda: datetime.now(tz=timezone.utc))
    filled_at: datetime | None = None
    filled_price: float | None = None

    def to_dict(self) -> dict:
        return {
            "order_id": self.order_id,
            "symbol": self.symbol,
            "side": self.side.value,
            "size": self.size,
            "price": self.price,
            "status": self.status.value,
            "created_at": self.created_at.isoformat(),
            "filled_at": self.filled_at.isoformat() if self.filled_at else None,
            "filled_price": self.filled_price,
        }


class OrderExecutor(ABC):
    """発注エグゼキュータの基底クラス。"""

    @abstractmethod
    def submit_market_order(self, symbol: str, side: OrderSide, size: float) -> Order:
        """成行注文を送信する。"""
        ...

    @abstractmethod
    def get_order_status(self, order_id: str) -> Order | None:
        """注文状況を取得する。"""
        ...

    @abstractmethod
    def cancel_order(self, order_id: str) -> bool:
        """注文をキャンセルする。"""
        ...


class MockOrderExecutor(OrderExecutor):
    """モック発注（ログ出力のみ）。

    即座に FILLED 扱いとし、現在の市場価格（最新close）で約定した体で返す。
    """

    def __init__(self, config: OrderConfig) -> None:
        self._config = config
        self._orders: dict[str, Order] = {}
        self._last_price: float = 0.0
        logger.info("モック発注モード初期化")

    def set_last_price(self, price: float) -> None:
        """最新の市場価格をセットする（約定価格の参照用）。"""
        self._last_price = price

    def submit_market_order(self, symbol: str, side: OrderSide, size: float) -> Order:
        """モック成行注文。即座に約定扱い。"""
        order_id = self._generate_id()
        now = datetime.now(tz=timezone.utc)

        # スリッページ模擬: 買いなら+0.05%, 売りなら-0.05%
        slippage = 0.0005
        if side == OrderSide.BUY:
            filled_price = self._last_price * (1 + slippage)
        else:
            filled_price = self._last_price * (1 - slippage)

        order = Order(
            order_id=order_id,
            symbol=symbol,
            side=side,
            size=size,
            status=OrderStatus.FILLED,
            created_at=now,
            filled_at=now,
            filled_price=filled_price,
        )
        self._orders[order_id] = order

        logger.info(
            "【モック約定】",
            extra={
                "order_id": order_id,
                "side": side.value,
                "size": size,
                "filled_price": filled_price,
                "symbol": symbol,
            },
        )
        return order

    def get_order_status(self, order_id: str) -> Order | None:
        return self._orders.get(order_id)

    def cancel_order(self, order_id: str) -> bool:
        order = self._orders.get(order_id)
        if order and order.status == OrderStatus.PENDING:
            order.status = OrderStatus.CANCELLED
            return True
        return False

    @staticmethod
    def _generate_id() -> str:
        raw = f"mock_{time.time_ns()}"
        return hashlib.sha256(raw.encode()).hexdigest()[:16]


class LiveOrderExecutor(OrderExecutor):
    """GMO Private API 経由の実発注（将来実装）。

    API キーを設定して mode=live に変更すれば動作する。
    現時点では NotImplementedError を投げる。
    """

    def __init__(self, config: OrderConfig, gmo_config: GmoConfig) -> None:
        if not gmo_config.api_key or not gmo_config.api_secret:
            raise RuntimeError(
                "Live モードには GMO_API_KEY と GMO_API_SECRET の設定が必要です"
            )
        self._api_key = gmo_config.api_key
        self._api_secret = gmo_config.api_secret
        self._config = config
        logger.info("Live発注モード初期化")
        # TODO: GMO Private API セッション初期化

    def submit_market_order(self, symbol: str, side: OrderSide, size: float) -> Order:
        # TODO: POST /private/v1/order で成行注文
        raise NotImplementedError("Live発注は未実装です。GMO Private APIの接続が必要です。")

    def get_order_status(self, order_id: str) -> Order | None:
        raise NotImplementedError("Live注文状況取得は未実装です。")

    def cancel_order(self, order_id: str) -> bool:
        raise NotImplementedError("Liveキャンセルは未実装です。")


def create_executor(order_config: OrderConfig, gmo_config: GmoConfig) -> OrderExecutor:
    """設定に応じた発注エグゼキュータを生成する。"""
    if order_config.mode == "live":
        return LiveOrderExecutor(order_config, gmo_config)
    return MockOrderExecutor(order_config)
