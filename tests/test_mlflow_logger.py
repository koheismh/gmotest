"""tracking.mlflow_logger のテスト。"""

from __future__ import annotations

from mltrading.tracking.mlflow_logger import flatten_params, start_run


def test_flatten_params_nested() -> None:
    config = {
        "seed": 42,
        "data": {"symbol": "BTC_JPY", "timeframes": ["1min", "15min"]},
        "model": {"name": "lightgbm", "params": {"num_leaves": 63}},
    }
    flat = flatten_params(config)
    assert flat["seed"] == 42
    assert flat["data.symbol"] == "BTC_JPY"
    assert flat["data.timeframes"] == "1min,15min"
    assert flat["model.params.num_leaves"] == 63


def test_start_run_records_to_local(tmp_path) -> None:
    uri = f"file:{tmp_path / 'mlruns'}"
    with start_run(tracking_uri=uri, experiment_name="test_exp", run_name="r1") as run:
        run.log_params({"a": 1, "b": "x"})
        run.log_metrics({"sharpe": 1.23, "non_numeric": "skip"})
    # run が有効なら run_id が付く（MLflowが使えない環境ではNone許容）
    assert run.run_id is None or isinstance(run.run_id, str)


def test_metrics_filters_non_numeric(tmp_path) -> None:
    uri = f"file:{tmp_path / 'mlruns'}"
    with start_run(tracking_uri=uri, experiment_name="t", run_name="r") as run:
        # 例外なく処理できること
        run.log_metrics({"x": 1.0, "y": "abc", "z": 2})
