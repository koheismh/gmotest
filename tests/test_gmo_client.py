"""data.gmo_client のテスト（実APIに依存しないモック）。"""

from __future__ import annotations

from datetime import date

import pandas as pd
import pytest

from mltrading.core.types import OHLCV_COLUMNS, Timeframe
from mltrading.data.gmo_client import (
    EARLIEST_INTRADAY_DATE,
    GmoApiError,
    GmoPublicClient,
)


class _FakeResponse:
    def __init__(self, status_code: int, body: dict | None = None, text: str = "") -> None:
        self.status_code = status_code
        self._body = body or {}
        self.text = text

    def json(self) -> dict:
        return self._body


class _FakeSession:
    """指定したレスポンス列を順に返すセッション。"""

    def __init__(self, responses: list[_FakeResponse]) -> None:
        self._responses = list(responses)
        self.calls: list[dict] = []

    def get(self, url: str, params: dict, timeout: float) -> _FakeResponse:
        self.calls.append({"url": url, "params": params})
        return self._responses.pop(0)


def _klines_body() -> dict:
    return {
        "status": 0,
        "data": [
            {
                "openTime": "1618588800000",
                "open": "6418255",
                "high": "6518250",
                "low": "6318250",
                "close": "6418253",
                "volume": "0.0001",
            },
            {
                "openTime": "1618588860000",
                "open": "6418251",
                "high": "6418252",
                "low": "6415250",
                "close": "6418245",
                "volume": "0.0002",
            },
        ],
    }


def _client(session: _FakeSession) -> GmoPublicClient:
    # min_interval=0 + sleep no-op でテストを高速化
    return GmoPublicClient(
        session=session,
        min_interval_sec=0.0,
        backoff_base_sec=0.0,
        sleep_func=lambda _s: None,
    )


def test_fetch_klines_parses_dataframe() -> None:
    session = _FakeSession([_FakeResponse(200, _klines_body())])
    client = _client(session)
    df = client.fetch_klines_for_date("BTC_JPY", Timeframe("1min"), date(2021, 4, 16))

    assert list(df.columns) == list(OHLCV_COLUMNS)
    assert df.index.tz is not None  # tz-aware
    assert df.index.is_monotonic_increasing
    assert len(df) == 2
    assert df.iloc[0]["open"] == pytest.approx(6418255.0)
    # 正しいクエリが送られている
    assert session.calls[0]["params"] == {
        "symbol": "BTC_JPY",
        "interval": "1min",
        "date": "20210416",
    }


def test_retries_on_500_then_succeeds() -> None:
    session = _FakeSession(
        [
            _FakeResponse(500, text="server error"),
            _FakeResponse(200, _klines_body()),
        ]
    )
    client = _client(session)
    df = client.fetch_klines_for_date("BTC_JPY", Timeframe("15min"), date(2021, 4, 16))
    assert len(df) == 2
    assert len(session.calls) == 2


def test_retries_on_api_status_nonzero() -> None:
    session = _FakeSession(
        [
            _FakeResponse(200, {"status": 5, "data": []}),
            _FakeResponse(200, _klines_body()),
        ]
    )
    client = _client(session)
    df = client.fetch_klines_for_date("BTC_JPY", Timeframe("1min"), date(2021, 4, 16))
    assert len(df) == 2


def test_gives_up_after_max_retries() -> None:
    session = _FakeSession([_FakeResponse(503) for _ in range(5)])
    client = GmoPublicClient(
        session=session,
        min_interval_sec=0.0,
        backoff_base_sec=0.0,
        max_retries=5,
        sleep_func=lambda _s: None,
    )
    with pytest.raises(GmoApiError):
        client.fetch_klines_for_date("BTC_JPY", Timeframe("1min"), date(2021, 4, 16))


def test_rejects_date_before_earliest() -> None:
    session = _FakeSession([])
    client = _client(session)
    too_old = date(EARLIEST_INTRADAY_DATE.year - 1, 1, 1)
    with pytest.raises(GmoApiError):
        client.fetch_klines_for_date("BTC_JPY", Timeframe("1min"), too_old)


def test_empty_data_returns_empty_frame() -> None:
    session = _FakeSession([_FakeResponse(200, {"status": 0, "data": []})])
    client = _client(session)
    df = client.fetch_klines_for_date("BTC_JPY", Timeframe("1min"), date(2021, 4, 16))
    assert df.empty
    assert list(df.columns) == list(OHLCV_COLUMNS)
