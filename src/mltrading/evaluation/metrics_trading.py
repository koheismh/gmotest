"""取引評価指標（シャープ / 最大DD / 勝率 / 損益比 / 累積リターン）。"""

from __future__ import annotations

import numpy as np
import pandas as pd

# 1年あたりの分数（年率化の基準）
_MINUTES_PER_YEAR = 365 * 24 * 60


def max_drawdown(equity: pd.Series) -> float:
    """最大ドローダウン（正の比率, 0〜1）。ピークからの最大下落率。"""
    if len(equity) == 0:
        return 0.0
    running_max = equity.cummax()
    drawdown = (equity - running_max) / running_max
    return float(-drawdown.min())  # 下落は負なので符号反転


def sharpe_ratio(equity: pd.Series, *, bar_minutes: int = 1) -> float:
    """エクイティ系列からシャープレシオ（年率化, 無リスク金利0）を算出する。"""
    if len(equity) < 3:
        return 0.0
    returns = equity.pct_change().dropna()
    std = returns.std(ddof=1)
    if std == 0 or np.isnan(std):
        return 0.0
    periods_per_year = _MINUTES_PER_YEAR / bar_minutes
    return float(returns.mean() / std * np.sqrt(periods_per_year))


def trading_metrics(
    trades: pd.DataFrame, equity: pd.Series, *, bar_minutes: int = 1
) -> dict[str, float]:
    """取引指標一式を算出する。

    trades: trades_to_frame の出力（pnl 列を含む）。
    equity: エクイティカーブ。
    """
    metrics: dict[str, float] = {}
    n_trades = int(len(trades))
    metrics["num_trades"] = float(n_trades)

    if n_trades > 0:
        pnl = trades["pnl"].to_numpy(dtype=float)
        wins = pnl[pnl > 0]
        losses = pnl[pnl < 0]
        metrics["win_rate"] = float(len(wins) / n_trades)
        avg_win = float(wins.mean()) if len(wins) > 0 else 0.0
        avg_loss = float(-losses.mean()) if len(losses) > 0 else 0.0
        metrics["avg_win"] = avg_win
        metrics["avg_loss"] = avg_loss
        metrics["profit_loss_ratio"] = float(avg_win / avg_loss) if avg_loss > 0 else 0.0
        metrics["total_pnl"] = float(pnl.sum())
    else:
        metrics.update(
            {"win_rate": 0.0, "avg_win": 0.0, "avg_loss": 0.0,
             "profit_loss_ratio": 0.0, "total_pnl": 0.0}
        )

    if equity is not None and len(equity) > 0:
        metrics["max_drawdown"] = max_drawdown(equity)
        metrics["sharpe"] = sharpe_ratio(equity, bar_minutes=bar_minutes)
        metrics["cumulative_return"] = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
        metrics["final_equity"] = float(equity.iloc[-1])
    else:
        metrics.update(
            {"max_drawdown": 0.0, "sharpe": 0.0, "cumulative_return": 0.0, "final_equity": 0.0}
        )

    return metrics
