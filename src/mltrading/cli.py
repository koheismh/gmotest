"""サブコマンド型CLIのエントリポイント。

`uv run mltrading <subcommand> --config <path>` 形式で実行する。
全コマンド共通で設定をロード・検証し（不正なら停止）、構造化ログを出す。
合否ゲートが fail の場合、evaluate / run-all は非ゼロ終了コードを返す（要件9.4）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import typer

from mltrading import __version__
from mltrading.config.loader import ConfigError, load_config
from mltrading.core.logging import configure_logging, get_logger
from mltrading.data.gmo_client import GmoPublicClient
from mltrading.pipeline.orchestrator import Orchestrator, Paths, StageError

app = typer.Typer(
    name="mltrading",
    help="ML trading logic development & backtesting platform (Phase 1).",
    no_args_is_help=True,
    add_completion=False,
)

ConfigOption = typer.Option(..., "--config", "-c", help="設定ファイル(YAML)のパス")


@app.callback()
def main() -> None:
    """ML trading platform CLI."""
    configure_logging()


def _load(config_path: Optional[str]):
    try:
        return load_config(config_path)
    except ConfigError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=2)


def _orchestrator(config_path: Optional[str], *, with_client: bool = False) -> Orchestrator:
    cfg = _load(config_path)
    client = GmoPublicClient() if with_client else None
    return Orchestrator(cfg, paths=Paths(), client=client)


@app.command()
def version() -> None:
    """バージョンを表示する。"""
    typer.echo(f"mltrading {__version__}")


@app.command(name="validate-config")
def validate_config(config: str = ConfigOption) -> None:
    """設定ファイルを検証する（問題なければOKを表示）。"""
    cfg = _load(config)
    typer.echo(f"OK: 設定は有効です (symbol={cfg.data.symbol}, model={cfg.model.name})")


@app.command(name="fetch-data")
def fetch_data(config: str = ConfigOption) -> None:
    """GMO公開APIからローソク足を取得・増分更新する。"""
    orch = _orchestrator(config, with_client=True)
    result = orch.fetch_data()
    typer.echo(json.dumps({"rows_added": result}, ensure_ascii=False))


@app.command(name="clean-data")
def clean_data(config: str = ConfigOption) -> None:
    """欠損・異常を処理し、品質サマリを出力する。"""
    orch = _orchestrator(config)
    try:
        summaries = orch.clean_data()
    except StageError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    typer.echo(json.dumps(summaries, ensure_ascii=False))


@app.command(name="build-features")
def build_features(config: str = ConfigOption) -> None:
    """マルチタイムフレーム特徴量を生成する。"""
    orch = _orchestrator(config)
    try:
        out = orch.build_features()
    except StageError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    typer.echo(json.dumps({"features": str(out)}, ensure_ascii=False))


@app.command()
def label(config: str = ConfigOption) -> None:
    """トリプルバリア法でラベリングする。"""
    orch = _orchestrator(config)
    try:
        out = orch.label()
    except StageError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    typer.echo(json.dumps({"labeled": str(out)}, ensure_ascii=False))


@app.command(name="run-all")
def run_all(
    config: str = ConfigOption,
    skip_fetch: bool = typer.Option(False, "--skip-fetch", help="データ取得をスキップ（取得済み前提）"),
) -> None:
    """パイプライン全体を通し実行する（取得→評価→合否判定）。"""
    log = get_logger("cli")
    orch = _orchestrator(config, with_client=not skip_fetch)
    try:
        report = orch.run_all(skip_fetch=skip_fetch)
    except StageError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(code=1)
    typer.echo(report.human_summary())
    passed = report.gate.passed if report.gate else False
    raise typer.Exit(code=0 if passed else 3)


if __name__ == "__main__":
    app()
