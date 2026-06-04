"""リアルタイムデータフィード（GMO公開APIポーリング）。

15分足確定ごとにOHLCVを取得し、推論に必要な本数分を保持する。
将来WebSocket対応に切り替え可能なインターフェース設計。
"""

from __future__ import annotations

import time
from collections import deque
from datetime import date, datetime, timedelta, timezone

import pandas as pd

from mltrading.core.logging import get_logger
from mltrading.core.types import OHLCV_COLUMNS, OHLCV_INDEX_NAME, Timeframe
from mltrading.data.gmo_client import GmoPublicClient

from trading_system.config import FeedConfig

logger = get_logger("data-feed")


class OHLCVBuffer:
    """指定本数分のOHLCVを保持するリングバッファ。"""

    def __init__(self, timeframe: Timeframe, max_bars: int) -> None:
        self._timeframe = timeframe
        self._max_bars = max_bars
        self._data: pd.DataFrame | None = None

    @property
    def timeframe(self) -> Timeframe:
        return self._timeframe

    @property
    def is_ready(self) -> bool:
        """推論に十分な本数が蓄積されているか。"""
        return self._data is not None and len(self._data) >= self._max_bars

    @property
    def latest_time(self) -> datetime | None:
        """最新バーのopen_time。"""
        if self._data is None or self._data.empty:
            return None
        return self._data.index[-1].to_pydatetime()  # type: ignore[union-attr]

    def get_dataframe(self) -> pd.DataFrame:
        """現在保持中のOHLCVを返す。"""
        if self._data is None:
            return _empty_ohlcv()
        return self._data.copy()

    def append(self, new_data: pd.DataFrame) -> int:
        """新規データを追加し、古いデータを切り捨てる。追加した行数を返す。"""
        if new_data.empty:
            return 0
        if self._data is None:
            self._data = new_data.tail(self._max_bars).copy()
            return len(self._data)
        # 既存データより新しいバーのみ追加
        last = self._data.index[-1]
        new_rows = new_data[new_data.index > last]
        if new_rows.empty:
            return 0
        self._data = pd.concat([self._data, new_rows]).tail(self._max_bars)
        return len(new_rows)


class DataFeed:
    """GMO公開APIからリアルタイムOHLCVを取得するフィード。

    ポーリング方式で、各時間足のバッファに蓄積する。
    """

    def __init__(self, config: FeedConfig, *, client: GmoPublicClient | None = None) -> None:
        self._config = config
        self._client = client or GmoPublicClient(min_interval_sec=1.0)
        self._symbol = config.symbol

        # 各時間足のバッファ
        self._buffers: dict[str, OHLCVBuffer] = {}
        base_tf = Timeframe(config.base_timeframe)
        self._buffers[config.base_timeframe] = OHLCVBuffer(
            base_tf, config.warmup_bars
        )
        for tf_str in config.context_timeframes:
            tf = Timeframe(tf_str)
            # context足はbase足の4倍程度あれば十分
            ctx_bars = max(config.warmup_bars // (tf.minutes // base_tf.minutes), 50)
            self._buffers[tf_str] = OHLCVBuffer(tf, ctx_bars)

    @property
    def is_ready(self) -> bool:
        """全バッファが推論可能な状態か。"""
        return all(buf.is_ready for buf in self._buffers.values())

    def get_base_ohlcv(self) -> pd.DataFrame:
        """base足のOHLCVを返す。"""
        return self._buffers[self._config.base_timeframe].get_dataframe()

    def get_context_ohlcv(self) -> dict[Timeframe, pd.DataFrame]:
        """context足のOHLCVを辞書で返す。"""
        result: dict[Timeframe, pd.DataFrame] = {}
        for tf_str in self._config.context_timeframes:
            tf = Timeframe(tf_str)
            result[tf] = self._buffers[tf_str].get_dataframe()
        return result

    def warmup(self) -> None:
        """過去データを取得してバッファをウォームアップする。"""
        logger.info("ウォームアップ開始", extra={"symbol": self._symbol})
        now = datetime.now(tz=timezone.utc)

        for tf_str, buf in self._buffers.items():
            tf = Timeframe(tf_str)
            # 必要な日数を計算（余裕を持って取得）
            bars_needed = buf._max_bars
            days_needed = max((bars_needed * tf.minutes) // (24 * 60) + 3, 3)

            frames: list[pd.DataFrame] = []
            for i in range(days_needed):
                day = (now - timedelta(days=i)).date()
                try:
                    df = self._client.fetch_klines_for_date(self._symbol, tf, day)
                    if not df.empty:
                        frames.append(df)
                except Exception as e:
                    logger.warning(
                        "ウォームアップ中のデータ取得エラー",
                        extra={"timeframe": tf_str, "date": str(day), "error": str(e)},
                    )

            if frames:
                combined = pd.concat(frames).sort_index()
                combined = combined[~combined.index.duplicated(keep="first")]
                # 未確定バー（現在進行中）を除外
                bar_duration = pd.Timedelta(minutes=tf.minutes)
                cutoff = now - bar_duration
                confirmed = combined[combined.index < cutoff]
                buf.append(confirmed)

            logger.info(
                "ウォームアップ完了",
                extra={"timeframe": tf_str, "bars": len(buf.get_dataframe())},
            )

    def poll(self) -> bool:
        """最新データをポーリングして新しいバーがあれば追加する。

        Returns:
            True: base足に新しい確定バーが追加された（推論トリガー）。
        """
        now = datetime.now(tz=timezone.utc)
        today = now.date()
        new_base_bar = False

        for tf_str, buf in self._buffers.items():
            tf = Timeframe(tf_str)
            try:
                df = self._client.fetch_klines_for_date(self._symbol, tf, today)
                if df.empty:
                    continue
                # 未確定バーを除外
                bar_duration = pd.Timedelta(minutes=tf.minutes)
                cutoff = now - bar_duration
                confirmed = df[df.index < cutoff]
                added = buf.append(confirmed)
                if added > 0:
                    logger.info(
                        "新規バー追加",
                        extra={"timeframe": tf_str, "added": added},
                    )
                    if tf_str == self._config.base_timeframe:
                        new_base_bar = True
            except Exception as e:
                logger.warning(
                    "ポーリングエラー",
                    extra={"timeframe": tf_str, "error": str(e)},
                )

        return new_base_bar


def _empty_ohlcv() -> pd.DataFrame:
    df = pd.DataFrame(columns=list(OHLCV_COLUMNS), dtype=float)
    df.index = pd.DatetimeIndex([], name=OHLCV_INDEX_NAME, tz=timezone.utc)
    return df
