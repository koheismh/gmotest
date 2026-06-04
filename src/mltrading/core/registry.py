"""汎用プラグインレジストリ。

特徴量・MLモデル等を文字列キーで登録し、設定ファイルの名前指定で
動的に解決する。新規ロジックは「ファイル追加 + register デコレータ」で
追加でき、本体コードの改修なしに拡張できる（要件3.3, 5.1）。
"""

from __future__ import annotations

from typing import Callable, Generic, Iterator, TypeVar

T = TypeVar("T")


class RegistryError(KeyError):
    """レジストリ操作で発生するエラー。"""


class Registry(Generic[T]):
    """名前 → オブジェクト（主にクラス）のレジストリ。"""

    def __init__(self, kind: str) -> None:
        """`kind` は人間可読な種別名（例: "feature", "model"）。"""
        self._kind = kind
        self._items: dict[str, T] = {}

    def register(self, name: str) -> Callable[[T], T]:
        """デコレータ。`name` でオブジェクトを登録する。

        重複登録は明確なエラーにする（意図しない上書きを防ぐ）。
        """
        if not name or not isinstance(name, str):
            raise RegistryError(f"{self._kind} の登録名は空でない文字列が必要です: {name!r}")

        def deco(obj: T) -> T:
            if name in self._items:
                raise RegistryError(
                    f"{self._kind} '{name}' は既に登録されています。"
                    f" 別の名前を使うか、重複登録を解消してください。"
                )
            self._items[name] = obj
            return obj

        return deco

    def get(self, name: str) -> T:
        """登録済みオブジェクトを取得する。未登録時は候補付きエラー。"""
        if name not in self._items:
            available = ", ".join(sorted(self._items)) or "(なし)"
            raise RegistryError(
                f"{self._kind} '{name}' は登録されていません。"
                f" 利用可能な{self._kind}: {available}"
            )
        return self._items[name]

    def names(self) -> list[str]:
        """登録済みの名前一覧（ソート済み）。"""
        return sorted(self._items)

    def __contains__(self, name: object) -> bool:
        return name in self._items

    def __len__(self) -> int:
        return len(self._items)

    def __iter__(self) -> Iterator[str]:
        return iter(self.names())
