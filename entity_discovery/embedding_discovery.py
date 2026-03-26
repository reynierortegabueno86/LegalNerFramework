"""
Módulo 3 - Descubrimiento de Entidades por Embeddings
Identifica entidades potenciales mediante clustering de embeddings.
"""
import json
import logging
from collections import Counter
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np

from config import cargar_config, obtener_idioma
from data_pipeline.data_loader import Documento

logger = logging.getLogger(__name__)


@dataclass
class ClusterEntidad:
    cluster_id: int
    terminos: list[str]
    centroide: list[float] = field(default_factory=list)
    etiqueta_sugerida: str = ""
    confianza: float = 0.0
    frecuencia_total: int = 0


class DescubridorEmbeddings:
    def __init__(self):
        cfg = cargar_config()
        self.cfg = cfg["embeddings"]
        self.ruta_salida = Path(self.cfg["salida"])
        self._modelo = None

    @property
    def modelo(self):
        if self._modelo is None:
            from sentence_transformers import SentenceTransformer
            nombre = self.cfg["modelo"]
            logger.info(f"Cargando modelo de embeddings: {nombre}")
            self._modelo = SentenceTransformer(nombre)
        return self._modelo

    def descubrir(self, documentos: list[Documento]) -> list[ClusterEntidad]:
        # 1. Recopilar frases nominales con frecuencia
        frases = self._recopilar_frases(documentos)
        if not frases:
            logger.warning("No se encontraron frases nominales para clustering")
            return []

        logger.info(f"Procesando {len(frases)} frases nominales únicas")

        # 2. Calcular embeddings
        textos = list(frases.keys())
        embeddings = self.modelo.encode(textos, show_progress_bar=True, batch_size=64)

        # 3. Clustering
        clusters = self._hacer_clustering(textos, embeddings, frases)

        # 4. Sugerir etiquetas
        for cluster in clusters:
            cluster.etiqueta_sugerida = self._sugerir_etiqueta(cluster)

        logger.info(f"Descubiertos {len(clusters)} clusters de entidades")
        return clusters

    def _recopilar_frases(self, documentos: list[Documento]) -> dict[str, int]:
        contador = Counter()
        for doc in documentos:
            for fn in doc.frases_nominales:
                fn_norm = fn.strip().lower()
                if len(fn_norm) > 2:
                    contador[fn_norm] += 1

        min_freq = self.cfg["min_frecuencia"]
        return {k: v for k, v in contador.items() if v >= min_freq}

    def _hacer_clustering(
        self,
        textos: list[str],
        embeddings: np.ndarray,
        frecuencias: dict[str, int],
    ) -> list[ClusterEntidad]:
        from sklearn.cluster import HDBSCAN
        from sklearn.preprocessing import normalize

        embeddings_norm = normalize(embeddings)

        clusterer = HDBSCAN(
            min_cluster_size=self.cfg["min_cluster_size"],
            metric="cosine",
            cluster_selection_method="eom",
        )
        etiquetas = clusterer.fit_predict(embeddings_norm)

        clusters = []
        for cluster_id in set(etiquetas):
            if cluster_id == -1:  # Ruido
                continue
            indices = [i for i, e in enumerate(etiquetas) if e == cluster_id]
            terminos = [textos[i] for i in indices]
            freq_total = sum(frecuencias.get(t, 0) for t in terminos)

            centroide = embeddings_norm[indices].mean(axis=0)

            clusters.append(
                ClusterEntidad(
                    cluster_id=int(cluster_id),
                    terminos=sorted(terminos, key=lambda t: -frecuencias.get(t, 0)),
                    centroide=centroide.tolist(),
                    frecuencia_total=freq_total,
                )
            )

        # Ordenar por frecuencia
        clusters.sort(key=lambda c: -c.frecuencia_total)
        return clusters

    _KEYWORDS_SUGERENCIA = {
        "es": [
            (["comisión", "parlamento", "consejo", "tribunal", "agencia", "autoridad", "banco central"], "ORG_PUBLIC"),
            (["reglamento", "directiva", "decisión", "ley", "decreto"], "LAW_EU_SECONDARY"),
            (["tratado"], "LAW_EU_PRIMARY"),
            (["artículo", "capítulo", "anexo", "sección"], "LAW_PART"),
            (["españa", "francia", "alemania", "italia", "estado miembro"], "GPE_STATE"),
            (["programa", "fondo", "mecanismo", "plan"], "PROGRAM"),
            (["presidente", "comisario", "secretario", "director"], "ROLE"),
            (["iso", "en ", "norma"], "STANDARD_REFERENCE"),
            (["enero", "febrero", "marzo", "abril", "mayo", "junio"], "DATE"),
            (["asunto c-", "asunto t-"], "ID_CASE"),
            (["empresa", "sociedad", "corporación"], "ORG_COMMERCIAL"),
            (["servicio"], "SERVICE"),
            (["producto"], "PRODUCT"),
            (["actividad", "tratamiento", "procesamiento"], "ACTIVITY"),
        ],
        "en": [
            (["commission", "parliament", "council", "court", "agency", "authority", "central bank"], "ORG_PUBLIC"),
            (["regulation", "directive", "decision", "law", "decree", "act"], "LAW_EU_SECONDARY"),
            (["treaty"], "LAW_EU_PRIMARY"),
            (["article", "chapter", "annex", "section", "recital"], "LAW_PART"),
            (["spain", "france", "germany", "italy", "member state"], "GPE_STATE"),
            (["programme", "program", "fund", "mechanism", "plan", "facility"], "PROGRAM"),
            (["president", "commissioner", "secretary", "director"], "ROLE"),
            (["iso", "en ", "standard"], "STANDARD_REFERENCE"),
            (["january", "february", "march", "april", "may", "june"], "DATE"),
            (["case c-", "case t-"], "ID_CASE"),
            (["company", "corporation", "ltd", "inc"], "ORG_COMMERCIAL"),
            (["service"], "SERVICE"),
            (["product"], "PRODUCT"),
            (["activity", "processing", "treatment"], "ACTIVITY"),
        ],
    }

    def _sugerir_etiqueta(self, cluster: ClusterEntidad) -> str:
        """Heurística simple para sugerir tipo de entidad basado en términos."""
        terminos_concat = " ".join(cluster.terminos).lower()

        cfg = cargar_config()
        idioma = obtener_idioma(cfg)
        reglas_sugerencia = self._KEYWORDS_SUGERENCIA.get(idioma, self._KEYWORDS_SUGERENCIA["es"])

        for palabras_clave, etiqueta in reglas_sugerencia:
            if any(pc in terminos_concat for pc in palabras_clave):
                return etiqueta

        return "UNKNOWN"

    def guardar(self, clusters: list[ClusterEntidad]):
        self.ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        datos = []
        for c in clusters:
            d = asdict(c)
            d.pop("centroide", None)  # No guardar centroide en JSON
            datos.append(d)
        with open(self.ruta_salida, "w", encoding="utf-8") as f:
            json.dump(datos, f, ensure_ascii=False, indent=2)
        logger.info(f"Guardados {len(clusters)} clusters en {self.ruta_salida}")

    def cargar(self) -> list[ClusterEntidad]:
        """Load clusters from saved JSON file."""
        if not self.ruta_salida.exists():
            return []
        with open(self.ruta_salida, "r", encoding="utf-8") as f:
            datos = json.load(f)
        clusters = [
            ClusterEntidad(
                cluster_id=d["cluster_id"],
                terminos=d["terminos"],
                etiqueta_sugerida=d.get("etiqueta_sugerida", ""),
                confianza=d.get("confianza", 0.0),
                frecuencia_total=d.get("frecuencia_total", 0),
            )
            for d in datos
        ]
        logger.info(f"Cargados {len(clusters)} clusters desde {self.ruta_salida}")
        return clusters
