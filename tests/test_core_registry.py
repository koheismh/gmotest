"""core.registry のテスト。"""

from __future__ import annotations

import pytest

from mltrading.core.registry import Registry, RegistryError


def test_register_and_get() -> None:
    reg: Registry[type] = Registry("feature")

    @reg.register("foo")
    class Foo:
        pass

    assert reg.get("foo") is Foo
    assert "foo" in reg
    assert reg.names() == ["foo"]
    assert len(reg) == 1


def test_get_unknown_raises_with_candidates() -> None:
    reg: Registry[type] = Registry("model")

    @reg.register("lightgbm")
    class _M:
        pass

    with pytest.raises(RegistryError) as exc:
        reg.get("xgboost")
    # エラーメッセージに種別名と候補が含まれること
    assert "model" in str(exc.value)
    assert "lightgbm" in str(exc.value)


def test_duplicate_registration_raises() -> None:
    reg: Registry[type] = Registry("feature")

    @reg.register("dup")
    class A:
        pass

    with pytest.raises(RegistryError):

        @reg.register("dup")
        class B:
            pass


def test_empty_name_raises() -> None:
    reg: Registry[type] = Registry("feature")
    with pytest.raises(RegistryError):
        reg.register("")


def test_iter_returns_sorted_names() -> None:
    reg: Registry[int] = Registry("thing")
    reg.register("b")(2)
    reg.register("a")(1)
    assert list(reg) == ["a", "b"]
