"""MLflow による実験トラッキング。

実験条件（params）・指標（metrics）・成果物（artifacts）を記録する（要件11）。
ローカル tracking_uri（./mlruns）に記録し、run_id をバンドルへ追跡可能にする。

MLflow が利用不可な環境でも本体パイプラインが止まらないよう、コンテキスト
マネージャ形式で薄くラップする。
"""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from mltrading.core.logging import get_logger


def _flatten(prefix: str, obj: Any, out: dict[str, Any]) -> None:
    """ネスト辞書を "a.b.c" 形式のフラットなparamsに変換する。"""
    if isinstance(obj, dict):
        for k, v in obj.items():
            _flatten(f"{prefix}.{k}" if prefix else str(k), v, out)
    elif isinstance(obj, (list, tuple)):
        out[prefix] = ",".join(str(x) for x in obj)
    else:
        out[prefix] = obj


def flatten_params(config: dict) -> dict[str, Any]:
    """設定辞書を MLflow params 用にフラット化する。"""
    out: dict[str, Any] = {}
    _flatten("", config, out)
    return out


class MlflowRun:
    """MLflow run のラッパー。run が無効な場合は no-op として振る舞う。"""

    def __init__(self, run_id: str | None, active: bool) -> None:
        self.run_id = run_id
        self._active = active
        self._log = get_logger("mlflow")

    def log_params(self, params: dict[str, Any]) -> None:
        if not self._active:
            return
        import mlflow

        # MLflow の制約に合わせて値を文字列化
        mlflow.log_params({k: str(v) for k, v in params.items()})

    def log_metrics(self, metrics: dict[str, float]) -> None:
        if not self._active:
            return
        import mlflow

        clean = {k: float(v) for k, v in metrics.items() if _is_number(v)}
        if clean:
            mlflow.log_metrics(clean)

    def log_artifact(self, path: str | Path) -> None:
        if not self._active:
            return
        import mlflow

        mlflow.log_artifact(str(path))


def _is_number(v: Any) -> bool:
    try:
        float(v)
        return True
    except (TypeError, ValueError):
        return False


@contextmanager
def start_run(
    *,
    tracking_uri: str,
    experiment_name: str,
    run_name: str | None = None,
) -> Iterator[MlflowRun]:
    """MLflow run を開始する。失敗時は no-op run を返して継続する。"""
    log = get_logger("mlflow")
    try:
        import mlflow

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)
        with mlflow.start_run(run_name=run_name) as active:
            run_id = active.info.run_id
            log.info("mlflow run started", extra={"run_id": run_id, "experiment": experiment_name})
            yield MlflowRun(run_id=run_id, active=True)
    except Exception as exc:  # pragma: no cover - 環境依存のフォールバック
        log.warning("mlflow unavailable; continuing without tracking", extra={"error": str(exc)})
        yield MlflowRun(run_id=None, active=False)
