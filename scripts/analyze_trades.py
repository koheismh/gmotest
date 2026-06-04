"""v11（ベスト設定）の取引を期間別に分析するスクリプト。"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from mltrading.config.loader import load_config
from mltrading.pipeline.orchestrator import Orchestrator, Paths


def main():
    cfg = load_config("configs/experiments/longterm_15m_11_ensemble.yaml")
    paths = Paths()
    orch = Orchestrator(cfg, paths=paths, today=date(2025, 5, 31))

    # パイプライン実行（キャッシュ済みなので高速）
    orch.clean_data()
    orch.build_features()
    orch.label()
    train_result = orch.train()
    bt = orch.backtest(train_result)

    trades = bt["trades"]
    if trades.empty:
        print("取引なし")
        return

    trades["entry_time"] = pd.to_datetime(trades["entry_time"], utc=True)
    trades["exit_time"] = pd.to_datetime(trades["exit_time"], utc=True)
    trades["month"] = trades["entry_time"].dt.to_period("M")
    trades["win"] = trades["pnl"] > 0

    print("=" * 60)
    print("期間別取引分析（v11 アンサンブル）")
    print("=" * 60)

    # 月別集計
    monthly = trades.groupby("month").agg(
        n_trades=("pnl", "count"),
        win_rate=("win", "mean"),
        total_pnl=("pnl", "sum"),
        avg_pnl=("pnl", "mean"),
        max_loss=("pnl", "min"),
        max_win=("pnl", "max"),
    ).round(2)
    print("\n[月別]")
    print(monthly.to_string())

    # 四半期別
    trades["quarter"] = trades["entry_time"].dt.to_period("Q")
    quarterly = trades.groupby("quarter").agg(
        n_trades=("pnl", "count"),
        win_rate=("win", "mean"),
        total_pnl=("pnl", "sum"),
        avg_pnl=("pnl", "mean"),
    ).round(2)
    print("\n[四半期別]")
    print(quarterly.to_string())

    # 曜日別
    trades["dow"] = trades["entry_time"].dt.day_name()
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    dow = trades.groupby("dow").agg(
        n_trades=("pnl", "count"),
        win_rate=("win", "mean"),
        total_pnl=("pnl", "sum"),
    ).reindex(dow_order).round(2)
    print("\n[曜日別]")
    print(dow.to_string())

    # 時間帯別
    trades["hour"] = trades["entry_time"].dt.hour
    hourly = trades.groupby("hour").agg(
        n_trades=("pnl", "count"),
        win_rate=("win", "mean"),
        total_pnl=("pnl", "sum"),
    ).round(2)
    print("\n[時間帯別（UTC）]")
    print(hourly.to_string())

    # 勝ち/負けの分布
    print("\n[損益分布]")
    print(f"  全取引: {len(trades)}")
    print(f"  勝ち: {trades['win'].sum()} ({trades['win'].mean()*100:.1f}%)")
    print(f"  平均勝ち幅: {trades[trades['win']]['pnl'].mean():.1f}")
    print(f"  平均負け幅: {trades[~trades['win']]['pnl'].mean():.1f}")
    print(f"  最大1回の損失: {trades['pnl'].min():.1f}")
    print(f"  最大1回の利益: {trades['pnl'].max():.1f}")

    # 連敗/連勝の分析
    wins = trades["win"].to_numpy()
    streaks = []
    current = 0
    current_type = None
    for w in wins:
        if w == current_type:
            current += 1
        else:
            if current_type is not None:
                streaks.append((current_type, current))
            current_type = w
            current = 1
    if current_type is not None:
        streaks.append((current_type, current))
    
    loss_streaks = [s for t, s in streaks if not t]
    win_streaks = [s for t, s in streaks if t]
    print(f"\n[連敗/連勝]")
    print(f"  最大連敗: {max(loss_streaks) if loss_streaks else 0}")
    print(f"  最大連勝: {max(win_streaks) if win_streaks else 0}")
    print(f"  平均連敗: {np.mean(loss_streaks):.1f}" if loss_streaks else "")

    # 最も損失が大きかった月のトレードを詳細表示
    worst_month = monthly["total_pnl"].idxmin()
    print(f"\n[最悪月 ({worst_month}) の詳細]")
    worst = trades[trades["month"] == worst_month]
    print(f"  取引数: {len(worst)}")
    print(f"  勝率: {worst['win'].mean()*100:.1f}%")
    print(f"  合計損益: {worst['pnl'].sum():.1f}")
    print(f"  方向内訳: Long={len(worst[worst['side']==1])}, Short={len(worst[worst['side']==-1])}")


if __name__ == "__main__":
    main()
