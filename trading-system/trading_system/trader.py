"""メイントレーディングループ。

15分足確定ごとに:
  1. データフィードをポーリング
  2. 新規バー確定 → シグナル生成
  3. シグナルに基づきポジション操作
  4. 状態をファイルに書き出し（ダッシュボード用）
"""

from __future__ import annotations

import signal
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from mltrading.core.logging import get_logger

from trading_system.config import TradingConfig, load_config
from trading_system.data_feed import DataFeed
from trading_system.order_manager import (
    MockOrderExecutor,
    OrderSide,
    create_executor,
)
from trading_system.position import PositionManager
from trading_system.signal_engine import SignalEngine
from trading_system.state import StateManager, TraderState

logger = get_logger("trader")

# グレースフルシャットダウン用
_running = True


def _signal_handler(signum: int, frame: object) -> None:
    global _running
    logger.info("シャットダウンシグナル受信", extra={"signal": signum})
    _running = False


class Trader:
    """メイントレーダー。"""

    def __init__(self, config: TradingConfig) -> None:
        self._config = config

        # コンポーネント初期化
        self._feed = DataFeed(config.feed)
        self._signal_engine = SignalEngine(config.bundle)
        self._executor = create_executor(config.order, config.gmo)
        self._positions = PositionManager(
            max_positions=config.order.max_positions,
            taker_fee_rate=config.order.taker_fee_rate,
        )
        self._state_mgr = StateManager(config.dashboard.state_file)
        self._state = self._state_mgr.load()

    def run(self) -> None:
        """メインループを開始する。"""
        global _running
        signal.signal(signal.SIGINT, _signal_handler)
        signal.signal(signal.SIGTERM, _signal_handler)

        self._state.status = "running"
        self._state.started_at = datetime.now(tz=timezone.utc).isoformat()
        self._save_state()

        logger.info("トレーダー起動")

        # ウォームアップ
        try:
            self._feed.warmup()
        except Exception as e:
            logger.error("ウォームアップ失敗", extra={"error": str(e)})
            self._state.status = "error"
            self._state.last_error = str(e)
            self._save_state()
            return

        logger.info(
            "ウォームアップ完了。ポーリング開始",
            extra={"interval_sec": self._config.feed.poll_interval_sec},
        )

        # メインループ
        while _running:
            try:
                self._tick()
            except Exception as e:
                logger.error("ティックエラー", extra={"error": str(e)})
                self._state.last_error = str(e)
                self._save_state()

            time.sleep(self._config.feed.poll_interval_sec)

        # シャットダウン
        self._state.status = "stopped"
        self._save_state()
        logger.info("トレーダー停止")

    def _tick(self) -> None:
        """1ティック（ポーリング → シグナル → 発注）。"""
        new_bar = self._feed.poll()

        # 最新価格を更新
        base_ohlcv = self._feed.get_base_ohlcv()
        if not base_ohlcv.empty:
            last_price = float(base_ohlcv["close"].iloc[-1])
            self._state.last_price = last_price
            self._state.last_bar_time = str(base_ohlcv.index[-1])

            # モックエグゼキュータに最新価格を設定
            if isinstance(self._executor, MockOrderExecutor):
                self._executor.set_last_price(last_price)

        if not new_bar:
            return

        if not self._feed.is_ready:
            logger.info("データ不足: ウォームアップ未完了")
            return

        # シグナル生成
        context = self._feed.get_context_ohlcv()
        sig = self._signal_engine.generate_signal(base_ohlcv, context)

        if sig is None:
            return

        self._state.add_signal(sig)

        # ポジション操作
        self._handle_signal(sig)

        # 状態保存
        self._save_state()

    def _handle_signal(self, sig) -> None:
        """シグナルに基づきポジションを操作する。"""
        symbol = self._config.feed.symbol
        size = self._config.order.position_size

        # 既存ポジションがあり、反対シグナルなら決済
        for pos in self._positions.open_positions:
            should_close = False
            if pos.is_long and sig.direction == -1:
                should_close = True
            elif not pos.is_long and sig.direction == 1:
                should_close = True
            elif sig.direction == 0:
                # ニュートラルでも決済（保守的）
                should_close = True

            if should_close:
                # 反対売買で決済
                close_side = OrderSide.SELL if pos.is_long else OrderSide.BUY
                order = self._executor.submit_market_order(symbol, close_side, pos.size)
                self._positions.close_position(pos.position_id, order)

        # 新規ポジション: 方向が+1/-1で、容量があれば建てる
        if sig.direction != 0 and self._positions.has_capacity:
            order_side = OrderSide.BUY if sig.direction == 1 else OrderSide.SELL
            order = self._executor.submit_market_order(symbol, order_side, size)
            self._positions.open_position(order)

    def _save_state(self) -> None:
        """現在の状態をファイルに保存する。"""
        pm = self._positions
        self._state.open_positions = [p.to_dict() for p in pm.open_positions]
        self._state.closed_trades = [t.to_dict() for t in pm.closed_trades]
        self._state.cumulative_pnl = pm.cumulative_pnl
        self._state_mgr.save(self._state)


def main() -> None:
    """エントリーポイント。"""
    import argparse

    parser = argparse.ArgumentParser(description="Phase 2 自動売買トレーダー")
    parser.add_argument(
        "--config",
        type=str,
        default="config.yaml",
        help="設定ファイルのパス（デフォルト: config.yaml）",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"設定ファイルが見つかりません: {config_path}", file=sys.stderr)
        sys.exit(1)

    config = load_config(config_path)
    trader = Trader(config)
    trader.run()


if __name__ == "__main__":
    main()
