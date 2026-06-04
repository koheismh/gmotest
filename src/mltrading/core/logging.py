"""構造化ログ。

JSON行（1行=1イベント）でログを出力し、AIエージェントや後段ツールが
機械的に解釈できるようにする（要件10.4）。
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from typing import Any

_CONFIGURED = False
_LOGGER_NAME = "mltrading"

# LogRecord の標準属性。これら以外を extra（context）として扱う。
_RESERVED = {
    "name", "msg", "args", "levelname", "levelno", "pathname", "filename",
    "module", "exc_info", "exc_text", "stack_info", "lineno", "funcName",
    "created", "msecs", "relativeCreated", "thread", "threadName",
    "processName", "process", "taskName", "stage",
}


class JsonFormatter(logging.Formatter):
    """LogRecord を JSON 1行に整形する。"""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(
                record.created, tz=timezone.utc
            ).isoformat(),
            "level": record.levelname,
            "stage": getattr(record, "stage", None),
            "message": record.getMessage(),
        }
        context = {
            key: value
            for key, value in record.__dict__.items()
            if key not in _RESERVED and not key.startswith("_")
        }
        if context:
            payload["context"] = context
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False, default=str)


def configure_logging(level: int = logging.INFO, *, force: bool = False) -> None:
    """ルートロガー（mltrading）に JSON ハンドラを設定する。"""
    global _CONFIGURED
    logger = logging.getLogger(_LOGGER_NAME)
    if _CONFIGURED and not force:
        return
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(level)
    logger.propagate = False
    _CONFIGURED = True


class _StageAdapter(logging.LoggerAdapter):
    """アダプタ固有の extra（stage）と呼び出し毎の extra をマージする。

    標準の LoggerAdapter は呼び出し毎の extra を自身の extra で上書き
    してしまうため、両者を統合するよう process をオーバーライドする。
    """

    def process(self, msg: Any, kwargs: Any) -> tuple[Any, Any]:
        extra = dict(self.extra or {})
        extra.update(kwargs.get("extra") or {})
        kwargs["extra"] = extra
        return msg, kwargs


def get_logger(stage: str | None = None) -> logging.LoggerAdapter:
    """ステージ名を付与したロガーを返す。

    使用例:
        log = get_logger("fetch-data")
        log.info("fetched", extra={"rows": 1000})
    """
    if not _CONFIGURED:
        configure_logging()
    base = logging.getLogger(_LOGGER_NAME if stage is None else f"{_LOGGER_NAME}.{stage}")
    return _StageAdapter(base, {"stage": stage})
