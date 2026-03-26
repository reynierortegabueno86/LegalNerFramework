"""
Módulo 9b - Expansión de Ontología
Integra nuevos tipos de entidades descubiertos en la ontología.
"""
import logging
import yaml
from pathlib import Path

from config import cargar_config, obtener_idioma
from ontology.entity_discovery import NuevoTipoEntidad

logger = logging.getLogger(__name__)


class ExpansorOntologia:
    def __init__(self, ruta_config: str | Path | None = None):
        self.ruta_config = Path(ruta_config) if ruta_config else (
            Path(__file__).parent.parent / "config" / "config.yaml"
        )

    def expandir(
        self,
        nuevos_tipos: list[NuevoTipoEntidad],
        umbral_confianza: float = 0.5,
        auto_aplicar: bool = False,
    ) -> list[dict]:
        """Propone expansiones a la ontología basadas en tipos descubiertos."""
        cfg = cargar_config()
        tipos_existentes = set(cfg["ontologia"]["tipos"].keys())

        propuestas = []
        for nuevo in nuevos_tipos:
            if nuevo.confianza < umbral_confianza:
                continue
            if nuevo.etiqueta_propuesta in tipos_existentes:
                continue

            propuesta = {
                "etiqueta": nuevo.etiqueta_propuesta,
                "descripcion": nuevo.descripcion,
                "ejemplos": nuevo.terminos_representativos[:5],
                "confianza": nuevo.confianza,
                "similitud_interna": nuevo.similitud_interna,
                "frecuencia": nuevo.frecuencia,
            }
            propuestas.append(propuesta)

        if auto_aplicar and propuestas:
            self._aplicar(propuestas, cfg)

        logger.info(
            f"Expansión de ontología: {len(propuestas)} nuevos tipos propuestos"
            f"{' (aplicados)' if auto_aplicar else ' (pendientes de revisión)'}"
        )
        return propuestas

    def _aplicar(self, propuestas: list[dict], cfg: dict):
        """Aplica las expansiones al archivo de configuración."""
        idioma = obtener_idioma(cfg)
        for p in propuestas:
            tipo_key = p["etiqueta"]
            if tipo_key not in cfg["ontologia"]["tipos"]:
                cfg["ontologia"]["tipos"][tipo_key] = {}
            cfg["ontologia"]["tipos"][tipo_key][idioma] = {
                "descripcion": p["descripcion"],
                "ejemplos": p["ejemplos"],
            }

        with open(self.ruta_config, "w", encoding="utf-8") as f:
            yaml.dump(cfg, f, allow_unicode=True, default_flow_style=False, sort_keys=False)

        logger.info(
            f"Ontología actualizada con {len(propuestas)} nuevos tipos en {self.ruta_config}"
        )
