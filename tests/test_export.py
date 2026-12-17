"""Prueba del feature store exportado para la web app."""

import pytest

from predict_future_sales import export as E

pytestmark = pytest.mark.skipif(
    not E.FEATURE_STORE_DIR.exists(),
    reason="Ejecutar antes: python -m predict_future_sales.export",
)


def test_feature_store_coincide_con_build_feature_frame() -> None:
    """Las variables de 1,000 pares de test coinciden con las del frame."""
    frame = E.build_frame(E.load_inputs())
    result = E.verify_feature_store(E.load_feature_store(), frame)
    assert result["pares_comparados"] == E.N_VERIFY
    assert result["coinciden"], result["diferencias_por_variable"]
