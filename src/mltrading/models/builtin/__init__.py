"""組込みMLモデル。

このパッケージを import すると、各モデルがレジストリに登録される。
"""

from mltrading.models.builtin import lightgbm_model, mlp_model  # noqa: F401

__all__ = ["lightgbm_model", "mlp_model"]
