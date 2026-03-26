"""
Módulo 2 - Extracción de Entidades por Reglas
Reglas regex de alta precisión para referencias legales (ES/EN).
"""
import json
import logging
import re
from dataclasses import dataclass, field, asdict
from pathlib import Path

from config import cargar_config, obtener_idioma
from data_pipeline.data_loader import Documento
from entity_discovery.patterns_es import PATRONES_LEGALES_ES
from entity_discovery.patterns_en import PATRONES_LEGALES_EN

logger = logging.getLogger(__name__)

PATTERN_REGISTRY = {
    "es": PATRONES_LEGALES_ES,
    "en": PATRONES_LEGALES_EN,
}


@dataclass
class EntidadCandidata:
    texto: str
    inicio: int
    fin: int
    etiqueta: str
    confianza: float
    fuente: str
    doc_id: str
    oracion: str = ""
    metadata: dict = field(default_factory=dict)


class ExtractorPatrones:
    def __init__(self):
        cfg = cargar_config()
        self.confianza_minima = cfg["reglas"]["confianza_minima"]
        self.max_longitud = cfg["reglas"]["max_longitud_entidad"]
        self.ruta_salida = Path(cfg["reglas"]["salida"])

        # Select patterns for the configured language
        idioma = obtener_idioma(cfg)
        patrones = PATTERN_REGISTRY.get(idioma, PATRONES_LEGALES_ES)

        # Compilar patrones
        self.patrones_compilados: dict[str, list[tuple[re.Pattern, float]]] = {}
        for etiqueta, lista_patrones in patrones.items():
            self.patrones_compilados[etiqueta] = [
                (re.compile(patron, re.IGNORECASE), confianza)
                for patron, confianza in lista_patrones
            ]

    def extraer_de_documentos(
        self, documentos: list[Documento]
    ) -> list[EntidadCandidata]:
        todas = []
        for doc in documentos:
            entidades = self._extraer_de_texto(doc.texto_limpio, doc.id)
            todas.extend(entidades)
            doc.metadata["n_entidades_reglas"] = len(entidades)

        # Deduplicar por (texto, inicio, fin, doc_id)
        vistas = set()
        unicas = []
        for e in todas:
            clave = (e.texto, e.inicio, e.fin, e.doc_id)
            if clave not in vistas:
                vistas.add(clave)
                unicas.append(e)

        logger.info(
            f"Extracción por reglas: {len(unicas)} entidades únicas "
            f"de {len(documentos)} documentos"
        )
        return unicas

    def _extraer_de_texto(
        self, texto: str, doc_id: str
    ) -> list[EntidadCandidata]:
        entidades = []
        for etiqueta, patrones in self.patrones_compilados.items():
            for patron, confianza in patrones:
                if confianza < self.confianza_minima:
                    continue
                for match in patron.finditer(texto):
                    span = match.group()
                    if len(span) > self.max_longitud:
                        continue
                    # Extraer oración contexto
                    inicio = match.start()
                    fin = match.end()
                    ctx_inicio = max(0, texto.rfind(".", 0, inicio) + 1)
                    ctx_fin = texto.find(".", fin)
                    if ctx_fin == -1:
                        ctx_fin = min(len(texto), fin + 200)
                    oracion = texto[ctx_inicio:ctx_fin].strip()

                    entidades.append(
                        EntidadCandidata(
                            texto=span,
                            inicio=inicio,
                            fin=fin,
                            etiqueta=etiqueta,
                            confianza=confianza,
                            fuente="reglas",
                            doc_id=doc_id,
                            oracion=oracion,
                        )
                    )
        return entidades

    def guardar(self, entidades: list[EntidadCandidata]):
        self.ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        datos = [asdict(e) for e in entidades]
        with open(self.ruta_salida, "w", encoding="utf-8") as f:
            json.dump(datos, f, ensure_ascii=False, indent=2)
        logger.info(f"Guardadas {len(entidades)} entidades en {self.ruta_salida}")

    def cargar(self) -> list[EntidadCandidata]:
        """Load candidate entities from saved JSON file."""
        if not self.ruta_salida.exists():
            return []
        with open(self.ruta_salida, "r", encoding="utf-8") as f:
            datos = json.load(f)
        entidades = [
            EntidadCandidata(
                texto=d["texto"], inicio=d["inicio"], fin=d["fin"],
                etiqueta=d["etiqueta"], confianza=d["confianza"],
                fuente=d["fuente"], doc_id=d["doc_id"],
                oracion=d.get("oracion", ""),
                metadata=d.get("metadata", {}),
            )
            for d in datos
        ]
        logger.info(f"Cargadas {len(entidades)} entidades desde {self.ruta_salida}")
        return entidades
