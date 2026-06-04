"""core.logging のテスト。"""

from __future__ import annotations

import json
import logging

from mltrading.core.logging import configure_logging, get_logger


def test_structured_log_is_valid_json(capsys) -> None:
    configure_logging(level=logging.INFO, force=True)
    log = get_logger("fetch-data")
    log.info("fetched klines", extra={"rows": 1000, "symbol": "BTC_JPY"})

    captured = capsys.readouterr()
    line = captured.err.strip().splitlines()[-1]
    payload = json.loads(line)

    assert payload["level"] == "INFO"
    assert payload["stage"] == "fetch-data"
    assert payload["message"] == "fetched klines"
    assert payload["context"]["rows"] == 1000
    assert payload["context"]["symbol"] == "BTC_JPY"
    assert "timestamp" in payload


def test_log_without_context(capsys) -> None:
    configure_logging(level=logging.INFO, force=True)
    log = get_logger("train")
    log.warning("low trade count")

    captured = capsys.readouterr()
    payload = json.loads(captured.err.strip().splitlines()[-1])
    assert payload["level"] == "WARNING"
    assert payload["stage"] == "train"
    assert "context" not in payload
