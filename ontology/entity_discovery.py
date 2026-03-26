"""
Módulo 9a - Descubrimiento Automático de Entidades
Detecta nuevos tipos de entidades no presentes en la ontología.
"""
import json
import logging
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from config import cargar_config, obtener_idioma
from entity_discovery.embedding_discovery import ClusterEntidad

logger = logging.getLogger(__name__)


@dataclass
class NuevoTipoEntidad:
    etiqueta_propuesta: str
    descripcion: str
    terminos_representativos: list[str]
    frecuencia: int
    similitud_interna: float
    confianza: float


class DescubridorEntidades:
    def __init__(self):
        cfg = cargar_config()
        self.cfg = cfg["descubrimiento"]
        self.ontologia = cfg["ontologia"]["tipos"]
        self.ruta_salida = Path(self.cfg["salida"])
        self._modelo = None

    @property
    def modelo(self):
        if self._modelo is None:
            from sentence_transformers import SentenceTransformer
            cfg = cargar_config()
            self._modelo = SentenceTransformer(cfg["embeddings"]["modelo"])
        return self._modelo

    def descubrir_nuevos_tipos(
        self, clusters: list[ClusterEntidad]
    ) -> list[NuevoTipoEntidad]:
        """Detecta clusters que no encajan en la ontología existente."""
        tipos_existentes = set(self.ontologia.keys())
        nuevos = []

        for cluster in clusters:
            # Ignorar clusters ya clasificados
            if cluster.etiqueta_sugerida in tipos_existentes:
                continue
            if cluster.etiqueta_sugerida == "UNKNOWN" and len(cluster.terminos) >= self.cfg["min_miembros_cluster"]:
                propuesta = self._analizar_cluster(cluster)
                if propuesta and propuesta.confianza >= self.cfg["umbral_novedad"]:
                    nuevos.append(propuesta)

        # Limitar
        nuevos = sorted(nuevos, key=lambda n: -n.confianza)[
            : self.cfg["max_nuevos_tipos"]
        ]

        logger.info(f"Descubiertos {len(nuevos)} posibles nuevos tipos de entidad")
        return nuevos

    def _analizar_cluster(self, cluster: ClusterEntidad) -> NuevoTipoEntidad | None:
        """Analiza un cluster para proponer un nuevo tipo de entidad."""
        terminos = cluster.terminos[:20]  # Max 20 para análisis
        if len(terminos) < self.cfg["min_miembros_cluster"]:
            return None

        # Calcular embeddings y similitud interna
        embeddings = self.modelo.encode(terminos)
        from sklearn.metrics.pairwise import cosine_similarity
        sim_matrix = cosine_similarity(embeddings)
        # Promedio de similitud excluyendo diagonal
        n = len(sim_matrix)
        sim_interna = (sim_matrix.sum() - n) / (n * (n - 1)) if n > 1 else 0

        # Generar etiqueta basada en palabras comunes
        etiqueta = self._generar_etiqueta(terminos)
        descripcion = self._generar_descripcion(terminos)

        return NuevoTipoEntidad(
            etiqueta_propuesta=etiqueta,
            descripcion=descripcion,
            terminos_representativos=terminos[:10],
            frecuencia=cluster.frecuencia_total,
            similitud_interna=float(sim_interna),
            confianza=float(sim_interna),  # Mayor coherencia = mayor confianza
        )

    _STOP_WORDS = {
        "es": {
            "de", "la", "el", "los", "las", "del", "al", "en", "con",
            "por", "para", "una", "un", "que", "y", "o", "a", "se",
        },
        "en": {
            "the", "a", "an", "of", "in", "to", "for", "and", "or",
            "on", "at", "by", "with", "from", "is", "are", "was", "were",
        },
    }

    _DESCRIPTION_TEMPLATE = {
        "es": 'Tipo de entidad descubierto automáticamente. Ejemplos: {ejemplos}',
        "en": 'Automatically discovered entity type. Examples: {ejemplos}',
    }

    def _generar_etiqueta(self, terminos: list[str]) -> str:
        """Genera una etiqueta descriptiva basada en palabras comunes."""
        palabras = Counter()
        cfg = cargar_config()
        idioma = obtener_idioma(cfg)
        stop_words = self._STOP_WORDS.get(idioma, self._STOP_WORDS["es"])
        for t in terminos:
            for palabra in t.lower().split():
                if palabra not in stop_words and len(palabra) > 2:
                    palabras[palabra] += 1

        if not palabras:
            return "NEW_TYPE" if idioma == "en" else "NUEVO_TIPO"

        top = [p for p, _ in palabras.most_common(2)]
        return "_".join(top).upper()

    def _generar_descripcion(self, terminos: list[str]) -> str:
        cfg = cargar_config()
        idioma = obtener_idioma(cfg)
        ejemplos = ", ".join(f'"{t}"' for t in terminos[:5])
        template = self._DESCRIPTION_TEMPLATE.get(idioma, self._DESCRIPTION_TEMPLATE["es"])
        return template.format(ejemplos=ejemplos)

    def guardar(self, nuevos: list[NuevoTipoEntidad]):
        self.ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        datos = [asdict(n) for n in nuevos]
        with open(self.ruta_salida, "w", encoding="utf-8") as f:
            json.dump(datos, f, ensure_ascii=False, indent=2)
        logger.info(f"Guardados {len(nuevos)} nuevos tipos en {self.ruta_salida}")
