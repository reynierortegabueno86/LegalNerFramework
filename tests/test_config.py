"""Smoke tests for configuration loading."""

from config import cargar_config, obtener_idioma, obtener


def test_cargar_config_returns_dict():
    cfg = cargar_config()
    assert isinstance(cfg, dict)


def test_config_has_proyecto():
    cfg = cargar_config()
    assert "proyecto" in cfg
    assert "nombre" in cfg["proyecto"]
    assert "version" in cfg["proyecto"]


def test_obtener_idioma_default():
    idioma = obtener_idioma()
    assert idioma in ("es", "en")


def test_obtener_dotted_key():
    version = obtener("proyecto.version")
    assert version is not None
