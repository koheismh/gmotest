"""Streamlit ダッシュボード。

トレーダーが書き出す状態ファイルを定期的に読み取り、
シグナル履歴・ポジション・PnL推移をリアルタイム表示する。

起動:
  uv run streamlit run trading_system/dashboard.py -- --state ./state/trader_state.json
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def load_state(state_file: Path) -> dict:
    """状態ファイルを読み込む。"""
    if not state_file.exists():
        return {}
    try:
        return json.loads(state_file.read_text(encoding="utf-8"))
    except Exception:
        return {}


def render_header(state: dict) -> None:
    """ヘッダー: ステータスと基本情報。"""
    col1, col2, col3, col4 = st.columns(4)

    status = state.get("status", "unknown")
    status_emoji = {"running": "🟢", "stopped": "🔴", "error": "🟡"}.get(status, "⚪")

    with col1:
        st.metric("ステータス", f"{status_emoji} {status}")
    with col2:
        last_price = state.get("last_price", 0)
        st.metric("最新価格", f"¥{last_price:,.0f}")
    with col3:
        cum_pnl = state.get("cumulative_pnl", 0)
        st.metric("累計損益", f"¥{cum_pnl:,.0f}", delta=f"¥{cum_pnl:,.0f}")
    with col4:
        n_trades = len(state.get("closed_trades", []))
        st.metric("取引回数", n_trades)


def render_signals(state: dict) -> None:
    """シグナル履歴テーブルとチャート。"""
    st.subheader("📊 シグナル履歴")

    signals = state.get("signal_history", [])
    if not signals:
        st.info("シグナルデータがありません。トレーダーを起動してください。")
        return

    df = pd.DataFrame(signals)
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df = df.sort_values("timestamp", ascending=False)

    # 方向を文字列に
    direction_map = {1: "🟢 LONG", -1: "🔴 SHORT", 0: "⚪ NEUTRAL"}
    df["方向"] = df["direction"].map(direction_map)

    # 最新20件を表示
    st.dataframe(
        df[["timestamp", "方向", "confidence", "proba_long", "proba_short", "proba_neutral"]]
        .head(20)
        .rename(columns={
            "timestamp": "時刻",
            "confidence": "確信度",
            "proba_long": "P(Long)",
            "proba_short": "P(Short)",
            "proba_neutral": "P(Neutral)",
        }),
        use_container_width=True,
        hide_index=True,
    )

    # シグナル推移チャート
    df_chart = df.sort_values("timestamp")
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_chart["timestamp"], y=df_chart["proba_long"],
        name="P(Long)", line=dict(color="green"),
    ))
    fig.add_trace(go.Scatter(
        x=df_chart["timestamp"], y=df_chart["proba_short"],
        name="P(Short)", line=dict(color="red"),
    ))
    fig.add_trace(go.Scatter(
        x=df_chart["timestamp"], y=df_chart["proba_neutral"],
        name="P(Neutral)", line=dict(color="gray", dash="dot"),
    ))
    fig.update_layout(
        title="シグナル確率推移",
        yaxis_title="確率",
        xaxis_title="時刻",
        height=350,
    )
    st.plotly_chart(fig, use_container_width=True)


def render_positions(state: dict) -> None:
    """オープンポジション。"""
    st.subheader("📈 オープンポジション")

    positions = state.get("open_positions", [])
    if not positions:
        st.info("オープンポジションはありません。")
        return

    last_price = state.get("last_price", 0)
    for pos in positions:
        side_emoji = "🟢" if pos["side"] == "BUY" else "🔴"
        entry_price = pos["entry_price"]
        size = pos["size"]

        # 未実現PnL計算
        if pos["side"] == "BUY":
            unrealized = (last_price - entry_price) * size
        else:
            unrealized = (entry_price - last_price) * size

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.write(f"{side_emoji} {pos['side']}")
        with col2:
            st.write(f"参入: ¥{entry_price:,.0f}")
        with col3:
            st.write(f"サイズ: {size} BTC")
        with col4:
            color = "green" if unrealized >= 0 else "red"
            st.markdown(f"未実現P&L: :{color}[¥{unrealized:,.0f}]")


def render_pnl(state: dict) -> None:
    """PnL推移。"""
    st.subheader("💰 損益推移")

    trades = state.get("closed_trades", [])
    if not trades:
        st.info("決済済みトレードがありません。")
        return

    df = pd.DataFrame(trades)
    df["exit_time"] = pd.to_datetime(df["exit_time"])
    df = df.sort_values("exit_time")
    df["累計損益"] = df["pnl"].cumsum()

    # PnL曲線
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df["exit_time"], y=df["累計損益"],
        fill="tozeroy", name="累計損益",
        line=dict(color="royalblue"),
    ))
    fig.update_layout(
        title="累計損益推移",
        yaxis_title="損益 (JPY)",
        xaxis_title="時刻",
        height=350,
    )
    st.plotly_chart(fig, use_container_width=True)

    # トレード一覧
    st.subheader("📋 トレード履歴")
    display_df = df[["exit_time", "side", "entry_price", "exit_price", "size", "pnl", "fee"]].copy()
    display_df.columns = ["決済時刻", "方向", "参入価格", "決済価格", "サイズ", "損益", "手数料"]
    st.dataframe(display_df.sort_values("決済時刻", ascending=False), use_container_width=True, hide_index=True)


def render_system_info(state: dict) -> None:
    """システム情報。"""
    with st.expander("🔧 システム情報"):
        col1, col2 = st.columns(2)
        with col1:
            st.write(f"**起動時刻:** {state.get('started_at', 'N/A')}")
            st.write(f"**最終更新:** {state.get('last_update', 'N/A')}")
        with col2:
            st.write(f"**最新バー時刻:** {state.get('last_bar_time', 'N/A')}")
            error = state.get("last_error")
            if error:
                st.error(f"最終エラー: {error}")


def main() -> None:
    """ダッシュボードのメイン。"""
    st.set_page_config(
        page_title="BTC/JPY 自動売買ダッシュボード",
        page_icon="📈",
        layout="wide",
    )

    st.title("📈 BTC/JPY 自動売買ダッシュボード")

    # 状態ファイルパス（コマンドライン引数 or デフォルト）
    # streamlit の sys.argv から --state を取得
    state_file = Path("./state/trader_state.json")
    args = sys.argv[1:]
    if "--state" in args:
        idx = args.index("--state")
        if idx + 1 < len(args):
            state_file = Path(args[idx + 1])

    # 自動更新
    st.sidebar.header("⚙️ 設定")
    auto_refresh = st.sidebar.checkbox("自動更新（5秒）", value=True)
    if auto_refresh:
        st.sidebar.info("5秒ごとに自動更新します")

    # 状態読み込み
    state = load_state(state_file)

    if not state:
        st.warning(
            f"状態ファイルが見つからないか空です: `{state_file}`\n\n"
            "トレーダーを起動してください:\n"
            "```bash\n"
            "uv run trader --config config.yaml\n"
            "```"
        )
        return

    # レンダリング
    render_header(state)
    st.divider()

    tab1, tab2, tab3 = st.tabs(["シグナル", "ポジション", "損益"])

    with tab1:
        render_signals(state)
    with tab2:
        render_positions(state)
    with tab3:
        render_pnl(state)

    render_system_info(state)

    # 自動更新
    if auto_refresh:
        import time as _time
        _time.sleep(5)
        st.rerun()


if __name__ == "__main__":
    main()
