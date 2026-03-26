"""
Módulo 1a - Carga de Documentos
Carga y normaliza documentos .txt del corpus legal EU en español.
"""
import json
import logging
import re
from pathlib import Path
from dataclasses import dataclass, field

from config import cargar_config, obtener_idioma, resolver_config_idioma

logger = logging.getLogger(__name__)


@dataclass
class Documento:
    id: str
    nombre_archivo: str
    texto_raw: str
    texto_limpio: str = ""
    oraciones: list[str] = field(default_factory=list)
    tokens: list[list[str]] = field(default_factory=list)
    frases_nominales: list[str] = field(default_factory=list)
    metadata: dict = field(default_factory=dict)


def guardar_documentos(documentos: list["Documento"], ruta: str | Path) -> Path:
    """Persist preprocessed documents to a JSONL file."""
    ruta = Path(ruta)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        for doc in documentos:
            linea = {
                "id": doc.id,
                "nombre_archivo": doc.nombre_archivo,
                "texto_raw": doc.texto_raw,
                "texto_limpio": doc.texto_limpio,
                "oraciones": doc.oraciones,
                "tokens": doc.tokens,
                "frases_nominales": doc.frases_nominales,
                "metadata": doc.metadata,
            }
            f.write(json.dumps(linea, ensure_ascii=False) + "\n")
    logger.info(f"Guardados {len(documentos)} documentos en {ruta}")
    return ruta


def cargar_documentos(ruta: str | Path) -> list["Documento"]:
    """Load preprocessed documents from a JSONL file."""
    ruta = Path(ruta)
    if not ruta.exists():
        return []
    documentos = []
    with open(ruta, "r", encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if not linea:
                continue
            d = json.loads(linea)
            documentos.append(Documento(
                id=d["id"],
                nombre_archivo=d["nombre_archivo"],
                texto_raw=d["texto_raw"],
                texto_limpio=d.get("texto_limpio", ""),
                oraciones=d.get("oraciones", []),
                tokens=d.get("tokens", []),
                frases_nominales=d.get("frases_nominales", []),
                metadata=d.get("metadata", {}),
            ))
    logger.info(f"Cargados {len(documentos)} documentos desde {ruta}")
    return documentos


class CargadorDocumentos:
    def __init__(self, directorio: str | Path | None = None):
        cfg = cargar_config()
        idioma = obtener_idioma(cfg)
        cfg_ingesta = resolver_config_idioma(cfg["ingesta"], idioma)
        self.directorio = Path(directorio or cfg["rutas"]["documentos_raw"])
        self.patrones_boilerplate = [
            re.compile(p) for p in cfg_ingesta["patrones_boilerplate"]
        ]
        self.encoding = cfg_ingesta["encoding"]

    def cargar_todos(self) -> list[Documento]:
        if not self.directorio.exists():
            logger.warning(f"Directorio no encontrado: {self.directorio}")
            return []

        documentos = []
        archivos = sorted(self.directorio.glob("*.txt"))
        logger.info(f"Encontrados {len(archivos)} documentos en {self.directorio}")

        for i, archivo in enumerate(archivos):
            try:
                doc = self._cargar_archivo(archivo, f"doc_{i:04d}")
                documentos.append(doc)
            except Exception as e:
                logger.error(f"Error cargando {archivo.name}: {e}")

        logger.info(f"Cargados {len(documentos)} documentos exitosamente")
        return documentos

    def _cargar_archivo(self, ruta: Path, doc_id: str) -> Documento:
        texto = ruta.read_text(encoding=self.encoding, errors="replace")
        texto = self._normalizar_encoding(texto)
        return Documento(
            id=doc_id,
            nombre_archivo=ruta.name,
            texto_raw=texto,
            metadata={"ruta": str(ruta), "tamano_bytes": ruta.stat().st_size},
        )

    def _normalizar_encoding(self, texto: str) -> str:
        texto = texto.replace("\r\n", "\n").replace("\r", "\n")
        texto = texto.replace("\u00a0", " ")  # non-breaking space
        texto = texto.replace("\u200b", "")   # zero-width space
        texto = texto.replace("\ufeff", "")   # BOM
        # Normalizar comillas
        texto = texto.replace("\u201c", '"').replace("\u201d", '"')
        texto = texto.replace("\u2018", "'").replace("\u2019", "'")
        # Normalizar guiones
        texto = texto.replace("\u2013", "-").replace("\u2014", "-")
        return texto
