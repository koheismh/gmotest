"""data.store / data.fetcher のテスト。"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from mltrading.core.types import OHLCV_COLUMNS, OHLCV_INDEX_NAME, Timeframe
from mltrading.data.fetcher import DataFetcher, daterange, resolve_period
from mltrading.data.gmo_client import EARLIEST_INTRADAY_DATE
from mltrading.data.store import OhlcvStore


def _make_ohlcv(day: date, n: int = 3) -> pd.DataFrame:
    idx = pd.date_range(
        start=pd.Timestamp(day, tz="UTC"), periods=n, freq="1min", name=OHLCV_INDEX_NAME
    )
    return pd.DataFrame(
        {
            "open": [100.0 + i for i in range(n)],
            "high": [101.0 + i for i in range(n)],
            "low": [99.0 + i for i in range(n)],
            "close": [100.5 + i for i in range(n)],
            "volume": [1.0 + i for i in range(n)],
        },
        index=idx,
    )


# ---------------- Store ----------------

def test_store_append_and_load(tmp_path) -> None:
    store = OhlcvStore(root=tmp_path)
    df = _make_ohlcv(date(2024, 1, 1))
    added = store.append(df, exchange="gmo", symbol="BTC_JPY", timeframe=Timeframe("1min"))
    assert added == 3

    loaded = store.load(exchange="gmo", symbol="BTC_JPY", timeframe=Timeframe("1min"))
    assert list(loaded.columns) == list(OHLCV_COLUMNS)
    assert len(loaded) == 3
    assert loaded.index.tz is not None


def test_store_dedup_on_append(tmp_path) -> None:
    store = OhlcvStore(root=tmp_path)
    df = _make_ohlcv(date(2024, 1, 1))
    store.append(df, exchange="gmo", symbol="BTC_JPY", timeframe=Timeframe("1min"))
    # 同じデータを再追加しても重複しない
    added = store.append(df, exchange="gmo", symbol="BTC_JPY", timeframe=Timeframe("1min"))
    assert added == 0
    loaded = store.load(exchange="gmo", symbol="BTC_JPY", timeframe=Timeframe("1min"))
    assert len(loaded) == 3


def test_store_loaded_dates(tmp_path) -> None:
    store = OhlcvStore(root=tmp_path)
    store.append(_make_ohlcv(date(2024, 1, 1)), exchange="gmo", symbol="BTC_JPY", timeframe=Timeframe("1min"))
    store.append(_make_ohlcv(date(2024, 2, 1)), exchange="gmo", symbol="BTC_JPY", timeframe=Timeframe("1min"))
    dates = store.loaded_dates(exchange="gmo", symbol="BTC_JPY", timeframe=Timeframe("1min"))
    assert pd.Timestamp("2024-01-01", tz="UTC") in dates
    assert pd.Timestamp("2024-02-01", tz="UTC") in dates


def test_store_load_range(tmp_path) -> None:
    store = OhlcvStore(root=tmp_path)
    store.append(_make_ohlcv(date(2024, 1, 1), n=5), exchange="gmo", symbol="BTC_JPY", timeframe=Timeframe("1min"))
    loaded = store.load(
        exchange="gmo",
        symbol="BTC_JPY",
        timeframe=Timeframe("1min"),
        start=pd.Timestamp("2024-01-01 00:02", tz="UTC"),
    )
    assert len(loaded) == 3


# ---------------- Fetcher ----------------

class _FakeClient:
    """日付ごとに固定のOHLCVを返すフェイク。呼ばれた日付を記録する。"""

    def __init__(self) -> None:
        self.requested_days: list[date] = []

    def fetch_klines_for_date(self, symbol: str, timeframe: Timeframe, day: date) -> pd.DataFrame:
        self.requested_days.append(day)
        return _make_ohlcv(day)


def test_daterange() -> None:
    days = list(daterange(date(2024, 1, 1), date(2024, 1, 3)))
    assert days == [date(2024, 1, 1), date(2024, 1, 2), date(2024, 1, 3)]


def test_fetch_range_basic(tmp_path) -> None:
    store = OhlcvStore(root=tmp_path)
    client = _FakeClient()
    fetcher = DataFetcher(client, store)
    report = fetcher.fetch_range(
        symbol="BTC_JPY", timeframe=Timeframe("1min"), start=date(2024, 1, 1), end=date(2024, 1, 3)
    )
    assert report.days_fetched == 3
    assert report.rows_added == 9
    assert not report.clamped


def test_fetch_range_incremental(tmp_path) -> None:
    store = OhlcvStore(root=tmp_path)
    client = _FakeClient()
    fetcher = DataFetcher(client, store)
    # 1回目
    fetcher.fetch_range(symbol="BTC_JPY", timeframe=Timeframe("1min"), start=date(2024, 1, 1), end=date(2024, 1, 2))
    client.requested_days.clear()
    # 2回目: 既存日はスキップし、新しい日のみ取得
    report = fetcher.fetch_range(
        symbol="BTC_JPY", timeframe=Timeframe("1min"), start=date(2024, 1, 1), end=date(2024, 1, 3)
    )
    assert report.days_skipped == 2
    assert report.days_fetched == 1
    assert client.requested_days == [date(2024, 1, 3)]


def test_fetch_range_clamps_before_earliest(tmp_path) -> None:
    store = OhlcvStore(root=tmp_path)
    client = _FakeClient()
    fetcher = DataFetcher(client, store)
    too_old = date(EARLIEST_INTRADAY_DATE.year - 1, 1, 1)
    report = fetcher.fetch_range(
        symbol="BTC_JPY", timeframe=Timeframe("1min"), start=too_old, end=EARLIEST_INTRADAY_DATE
    )
    assert report.clamped
    assert report.effective_start == EARLIEST_INTRADAY_DATE
    # 最古日より前は取得しない
    assert all(d >= EARLIEST_INTRADAY_DATE for d in client.requested_days)


def test_resolve_period_lookback() -> None:
    start, end = resolve_period(
        lookback_days=30, start=None, end=None, today=date(2024, 2, 1)
    )
    assert end == date(2024, 2, 1)
    assert start == date(2024, 1, 2)


def test_resolve_period_explicit() -> None:
    start, end = resolve_period(
        lookback_days=None, start=date(2022, 1, 1), end=date(2022, 6, 1), today=date(2024, 1, 1)
    )
    assert start == date(2022, 1, 1)
    assert end == date(2022, 6, 1)
