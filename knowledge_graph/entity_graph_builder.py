"""
Módulo 11 - Construcción de Grafo de Conocimiento
Normaliza, deduplica y vincula entidades entre documentos.
"""
import json
import logging
import re
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field, asdict
from pathlib import Path

from config import cargar_config

logger = logging.getLogger(__name__)


@dataclass
class NodoEntidad:
    id: str
    texto_canonico: str
    tipo: str
    variantes: list[str] = field(default_factory=list)
    documentos: list[str] = field(default_factory=list)
    frecuencia: int = 0
    metadata: dict = field(default_factory=dict)


@dataclass
class RelacionEntidad:
    origen: str
    destino: str
    tipo_relacion: str
    peso: float = 1.0
    documentos: list[str] = field(default_factory=list)


class ConstructorGrafo:
    def __init__(self):
        cfg = cargar_config()
        self.umbral_similitud = cfg["grafo"]["umbral_similitud"]
        self.ruta_salida = Path(cfg["grafo"]["salida"])
        self.nodos: dict[str, NodoEntidad] = {}
        self.relaciones: list[RelacionEntidad] = []

    def construir(self, dataset: list[dict]) -> dict:
        """Construye el grafo de conocimiento a partir del dataset anotado."""
        logger.info("Construyendo grafo de conocimiento...")

        # 1. Extraer y normalizar entidades
        entidades_raw = self._extraer_entidades(dataset)

        # 2. Deduplicar
        self._deduplicar(entidades_raw)

        # 3. Vincular entidades co-ocurrentes
        self._vincular_coocurrencias(dataset)

        grafo = {
            "nodos": [asdict(n) for n in self.nodos.values()],
            "relaciones": [asdict(r) for r in self.relaciones],
            "estadisticas": {
                "total_nodos": len(self.nodos),
                "total_relaciones": len(self.relaciones),
                "tipos_entidad": list(
                    set(n.tipo for n in self.nodos.values())
                ),
            },
        }

        logger.info(
            f"Grafo construido: {len(self.nodos)} nodos, "
            f"{len(self.relaciones)} relaciones"
        )
        return grafo

    def _extraer_entidades(self, dataset: list[dict]) -> list[dict]:
        """Extrae todas las entidades del dataset."""
        entidades = []
        for muestra in dataset:
            texto = muestra["text"]
            doc_id = muestra.get("doc_id", "unknown")
            for ent in muestra.get("entities", []):
                texto_ent = texto[ent["start"]:ent["end"]]
                entidades.append({
                    "texto": texto_ent,
                    "tipo": ent["label"],
                    "doc_id": doc_id,
                })
        return entidades

    def _deduplicar(self, entidades: list[dict]):
        """Agrupa variantes de la misma entidad."""
        por_forma_canonica = defaultdict(list)

        for ent in entidades:
            forma = self._normalizar(ent["texto"])
            por_forma_canonica[forma].append(ent)

        for forma, grupo in por_forma_canonica.items():
            if not grupo:
                continue

            # Seleccionar texto canónico (el más frecuente)
            textos = [e["texto"] for e in grupo]
            texto_canonico = max(set(textos), key=textos.count)

            # Tipo más frecuente
            tipos = [e["tipo"] for e in grupo]
            tipo = max(set(tipos), key=tipos.count)

            # Documentos
            docs = list(set(e["doc_id"] for e in grupo))

            # Variantes
            variantes = list(set(textos))

            nodo_id = f"{tipo}_{forma[:50]}"
            self.nodos[nodo_id] = NodoEntidad(
                id=nodo_id,
                texto_canonico=texto_canonico,
                tipo=tipo,
                variantes=variantes,
                documentos=docs,
                frecuencia=len(grupo),
            )

    def _vincular_coocurrencias(self, dataset: list[dict]):
        """Crea relaciones entre entidades que co-ocurren en la misma oración."""
        for muestra in dataset:
            texto = muestra["text"]
            entidades_muestra = []
            for ent in muestra.get("entities", []):
                texto_ent = texto[ent["start"]:ent["end"]]
                forma = self._normalizar(texto_ent)
                tipo = ent["label"]
                nodo_id = f"{tipo}_{forma[:50]}"
                if nodo_id in self.nodos:
                    entidades_muestra.append(nodo_id)

            # Crear relaciones entre pares
            for i in range(len(entidades_muestra)):
                for j in range(i + 1, len(entidades_muestra)):
                    origen = entidades_muestra[i]
                    destino = entidades_muestra[j]
                    if origen != destino:
                        self.relaciones.append(
                            RelacionEntidad(
                                origen=origen,
                                destino=destino,
                                tipo_relacion="coocurrencia",
                                documentos=[muestra.get("doc_id", "")],
                            )
                        )

        # Deduplicar relaciones
        rel_map = {}
        for r in self.relaciones:
            clave = (r.origen, r.destino, r.tipo_relacion)
            if clave not in rel_map:
                rel_map[clave] = r
            else:
                rel_map[clave].peso += 1
                rel_map[clave].documentos.extend(r.documentos)

        self.relaciones = list(rel_map.values())
        for r in self.relaciones:
            r.documentos = list(set(r.documentos))

    def _normalizar(self, texto: str) -> str:
        """Normaliza texto para comparación."""
        texto = texto.lower().strip()
        texto = unicodedata.normalize("NFKD", texto)
        texto = re.sub(r"[^\w\s]", "", texto)
        texto = re.sub(r"\s+", "_", texto)
        return texto

    def guardar(self, grafo: dict):
        self.ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ruta_salida, "w", encoding="utf-8") as f:
            json.dump(grafo, f, ensure_ascii=False, indent=2)
        logger.info(f"Grafo guardado en {self.ruta_salida}")
