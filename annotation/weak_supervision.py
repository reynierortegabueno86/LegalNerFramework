"""
Módulo 5 - Motor de Supervisión Débil
Combina señales de reglas, LLM y embeddings usando agregación probabilística.
"""
import json
import logging
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path

from config import cargar_config
from entity_discovery.pattern_extractor import EntidadCandidata
from entity_discovery.embedding_discovery import ClusterEntidad
from annotation.llm_labeler import EtiquetaLLM

logger = logging.getLogger(__name__)


@dataclass
class AnotacionSilver:
    texto: str
    inicio: int
    fin: int
    etiqueta: str
    confianza: float
    fuentes: list[str]
    doc_id: str
    oracion: str = ""
    votos: dict = field(default_factory=dict)


@dataclass
class MuestraDataset:
    text: str
    entities: list[dict]
    doc_id: str = ""


class MotorSupervisionDebil:
    def __init__(self):
        cfg = cargar_config()
        self.cfg = cfg["supervision_debil"]
        self.pesos = self.cfg["pesos"]
        self.estrategia = self.cfg["estrategia"]
        self.umbral_acuerdo = self.cfg["umbral_acuerdo"]
        self.ruta_salida = Path(self.cfg["salida"])

    def agregar(
        self,
        entidades_reglas: list[EntidadCandidata],
        etiquetas_llm: list[EtiquetaLLM],
        clusters: list[ClusterEntidad],
        documentos: list,
    ) -> list[MuestraDataset]:
        """Combina todas las fuentes de anotación en un dataset silver."""

        # Indexar por (doc_id, inicio, fin)
        candidatos: dict[tuple, dict[str, list]] = defaultdict(
            lambda: {"votos": [], "info": None}
        )

        # Agregar votos de reglas
        for e in entidades_reglas:
            clave = (e.doc_id, e.inicio, e.fin)
            candidatos[clave]["votos"].append(
                {"fuente": "reglas", "etiqueta": e.etiqueta, "confianza": e.confianza}
            )
            candidatos[clave]["info"] = {
                "texto": e.texto,
                "inicio": e.inicio,
                "fin": e.fin,
                "doc_id": e.doc_id,
                "oracion": e.oracion,
            }

        # Agregar votos de LLM
        for e in etiquetas_llm:
            clave = (e.doc_id, e.inicio, e.fin)
            if e.etiqueta_llm != "UNKNOWN":
                candidatos[clave]["votos"].append(
                    {"fuente": "llm", "etiqueta": e.etiqueta_llm, "confianza": e.confianza}
                )
                if candidatos[clave]["info"] is None:
                    candidatos[clave]["info"] = {
                        "texto": e.texto_entidad,
                        "inicio": e.inicio,
                        "fin": e.fin,
                        "doc_id": e.doc_id,
                        "oracion": e.oracion,
                    }

        # Agregar votos de clusters (match por texto)
        cluster_map = {}
        for cluster in clusters:
            if cluster.etiqueta_sugerida and cluster.etiqueta_sugerida != "UNKNOWN":
                for termino in cluster.terminos:
                    cluster_map[termino.lower()] = cluster.etiqueta_sugerida

        for clave, datos in candidatos.items():
            if datos["info"]:
                texto_lower = datos["info"]["texto"].lower()
                if texto_lower in cluster_map:
                    datos["votos"].append(
                        {
                            "fuente": "embeddings",
                            "etiqueta": cluster_map[texto_lower],
                            "confianza": 0.7,
                        }
                    )

        # Resolver etiquetas
        anotaciones = []
        for clave, datos in candidatos.items():
            if not datos["votos"] or datos["info"] is None:
                continue

            etiqueta, confianza, fuentes = self._resolver(datos["votos"])
            if confianza >= self.umbral_acuerdo:
                anotaciones.append(
                    AnotacionSilver(
                        texto=datos["info"]["texto"],
                        inicio=datos["info"]["inicio"],
                        fin=datos["info"]["fin"],
                        etiqueta=etiqueta,
                        confianza=confianza,
                        fuentes=fuentes,
                        doc_id=datos["info"]["doc_id"],
                        oracion=datos["info"]["oracion"],
                    )
                )

        # Convertir a formato dataset agrupado por oración
        dataset = self._construir_dataset(anotaciones, documentos)

        logger.info(
            f"Supervisión débil: {len(anotaciones)} anotaciones -> "
            f"{len(dataset)} muestras de entrenamiento"
        )
        return dataset

    def _resolver(self, votos: list[dict]) -> tuple[str, float, list[str]]:
        if self.estrategia == "mayoria":
            return self._voto_mayoria(votos)
        else:
            return self._confianza_ponderada(votos)

    def _voto_mayoria(self, votos: list[dict]) -> tuple[str, float, list[str]]:
        conteo = defaultdict(float)
        fuentes_por_etiqueta = defaultdict(list)
        for v in votos:
            conteo[v["etiqueta"]] += 1
            fuentes_por_etiqueta[v["etiqueta"]].append(v["fuente"])

        mejor = max(conteo, key=conteo.get)
        total = sum(conteo.values())
        confianza = conteo[mejor] / total
        return mejor, confianza, fuentes_por_etiqueta[mejor]

    def _confianza_ponderada(self, votos: list[dict]) -> tuple[str, float, list[str]]:
        puntajes = defaultdict(float)
        fuentes_por_etiqueta = defaultdict(list)

        for v in votos:
            peso = self.pesos.get(v["fuente"], 0.5)
            puntajes[v["etiqueta"]] += v["confianza"] * peso
            fuentes_por_etiqueta[v["etiqueta"]].append(v["fuente"])

        mejor = max(puntajes, key=puntajes.get)
        # Normalizar confianza
        total = sum(puntajes.values())
        confianza = puntajes[mejor] / total if total > 0 else 0
        return mejor, confianza, fuentes_por_etiqueta[mejor]

    def _construir_dataset(
        self, anotaciones: list[AnotacionSilver], documentos: list
    ) -> list[MuestraDataset]:
        """Agrupa anotaciones por oración para crear muestras de entrenamiento."""
        # Agrupar por (doc_id, oracion)
        por_oracion = defaultdict(list)
        for a in anotaciones:
            if a.oracion:
                por_oracion[(a.doc_id, a.oracion)].append(a)

        dataset = []
        for (doc_id, oracion), anots in por_oracion.items():
            entidades = []
            for a in anots:
                # Recalcular offset relativo a la oración
                pos = oracion.find(a.texto)
                if pos >= 0:
                    entidades.append(
                        {
                            "start": pos,
                            "end": pos + len(a.texto),
                            "label": a.etiqueta,
                        }
                    )

            if entidades:
                dataset.append(
                    MuestraDataset(
                        text=oracion, entities=entidades, doc_id=doc_id
                    )
                )

        return dataset

    def guardar(self, dataset: list[MuestraDataset]):
        self.ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ruta_salida, "w", encoding="utf-8") as f:
            for muestra in dataset:
                linea = {
                    "text": muestra.text,
                    "entities": muestra.entities,
                    "doc_id": muestra.doc_id,
                }
                f.write(json.dumps(linea, ensure_ascii=False) + "\n")
        logger.info(f"Guardado dataset silver con {len(dataset)} muestras en {self.ruta_salida}")

    def cargar(self) -> list[MuestraDataset]:
        """Load silver dataset from saved JSONL file."""
        if not self.ruta_salida.exists():
            return []
        dataset = []
        with open(self.ruta_salida, "r", encoding="utf-8") as f:
            for linea in f:
                linea = linea.strip()
                if not linea:
                    continue
                d = json.loads(linea)
                dataset.append(MuestraDataset(
                    text=d["text"],
                    entities=d["entities"],
                    doc_id=d.get("doc_id", ""),
                ))
        logger.info(f"Cargado dataset silver con {len(dataset)} muestras desde {self.ruta_salida}")
        return dataset
