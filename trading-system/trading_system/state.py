"""トレーダー状態の永続化。

ダッシュボードとの共有および再起動時の復元に使う。
JSON ファイルに定期的に書き出す。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from mltrading.core.logging import get_logger

from trading_system.signal_engine import Signal

logger = get_logger("state")


@dataclass
class TraderState:
    """トレーダーの現在状態（ダッシュボード共有用）。"""

    # 基本情報
    status: str = "stopped"          # running | stopped | error
    started_at: str | None = None
    last_update: str | None = None

    # シグナル履歴
    signal_history: list[dict] = field(default_factory=list)

    # ポジション・トレード
    open_positions: list[dict] = field(default_factory=list)
    closed_trades: list[dict] = field(default_factory=list)
    cumulative_pnl: float = 0.0

    # 最新マーケット情報
    last_price: float = 0.0
    last_bar_time: str | None = None

    # エラー
    last_error: str | None = None

    def add_signal(self, signal: Signal) -> None:
        """シグナルを履歴に追加する。"""
        entry = {
            "timestamp": signal.timestamp.isoformat(),
            "direction": signal.direction,
            "confidence": signal.confidence,
            "proba_long": signal.proba_long,
            "proba_short": signal.proba_short,
            "proba_neutral": signal.proba_neutral,
        }
        self.signal_history.append(entry)
        # 最新500件に制限
        if len(self.signal_history) > 500:
            self.signal_history = self.signal_history[-500:]

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "started_at": self.started_at,
            "last_update": self.last_update,
            "signal_history": self.signal_history,
            "open_positions": self.open_positions,
            "closed_trades": self.closed_trades,
            "cumulative_pnl": self.cumulative_pnl,
            "last_price": self.last_price,
            "last_bar_time": self.last_bar_time,
            "last_error": self.last_error,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TraderState":
        return cls(
            status=data.get("status", "stopped"),
            started_at=data.get("started_at"),
            last_update=data.get("last_update"),
            signal_history=data.get("signal_history", []),
            open_positions=data.get("open_positions", []),
            closed_trades=data.get("closed_trades", []),
            cumulative_pnl=data.get("cumulative_pnl", 0.0),
            last_price=data.get("last_price", 0.0),
            last_bar_time=data.get("last_bar_time"),
            last_error=data.get("last_error"),
        )


class StateManager:
    """状態をJSONファイルに永続化する。"""

    def __init__(self, state_file: str | Path) -> None:
        self._path = Path(state_file)
        self._path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, state: TraderState) -> None:
        """状態をファイルに書き出す。"""
        state.last_update = datetime.now(tz=timezone.utc).isoformat()
        data = state.to_dict()
        # アトミック書き込み
        tmp_path = self._path.with_suffix(".tmp")
        tmp_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp_path.replace(self._path)

    def load(self) -> TraderState:
        """ファイルから状態を復元する。存在しなければ初期状態を返す。"""
        if not self._path.exists():
            return TraderState()
        try:
            data = json.loads(self._path.read_text(encoding="utf-8"))
            return TraderState.from_dict(data)
        except Exception as e:
            logger.warning("状態ファイルの読み込みに失敗", extra={"error": str(e)})
            return TraderState()
