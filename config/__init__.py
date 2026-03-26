import yaml
from pathlib import Path
from typing import Any

_CONFIG_PATH = Path(__file__).parent / "config.yaml"
_config: dict | None = None


def cargar_config(ruta: str | Path | None = None) -> dict[str, Any]:
    global _config
    if _config is None or ruta is not None:
        p = Path(ruta) if ruta else _CONFIG_PATH
        with open(p, "r", encoding="utf-8") as f:
            _config = yaml.safe_load(f)
    return _config


def obtener_idioma(cfg: dict | None = None) -> str:
    """Returns the configured language ('es' or 'en')."""
    if cfg is None:
        cfg = cargar_config()
    return cfg.get("proyecto", {}).get("idioma", "es")


def resolver_config_idioma(seccion: dict, idioma: str) -> dict:
    """Merges language-specific sub-keys into a flat config dict.

    Given a config section like:
        {"modelo": "shared_model", "es": {"spacy_model": "es_core_news_lg"}, "en": {"spacy_model": "en_core_web_trf"}}
    and idioma="es", returns:
        {"modelo": "shared_model", "spacy_model": "es_core_news_lg"}
    """
    resultado = {}
    for k, v in seccion.items():
        if k not in ("es", "en"):
            resultado[k] = v
    # Overlay language-specific keys
    lang_specific = seccion.get(idioma, {})
    if isinstance(lang_specific, dict):
        resultado.update(lang_specific)
    return resultado


def obtener(clave: str, default: Any = None) -> Any:
    """Acceso por clave punteada: obtener('entrenamiento.epochs')"""
    cfg = cargar_config()
    partes = clave.split(".")
    valor = cfg
    for p in partes:
        if isinstance(valor, dict):
            valor = valor.get(p)
        else:
            return default
    return valor if valor is not None else default
