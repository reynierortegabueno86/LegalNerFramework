"""
Módulo 1b - Preprocesamiento
Limpieza, segmentación, tokenización y extracción de frases nominales.
"""
import logging
import re
from typing import Optional

from config import cargar_config, obtener_idioma, resolver_config_idioma
from data_pipeline.data_loader import Documento

logger = logging.getLogger(__name__)


class Preprocesador:
    def __init__(self):
        cfg = cargar_config()
        idioma = obtener_idioma(cfg)
        self.cfg_ingesta = resolver_config_idioma(cfg["ingesta"], idioma)
        self._nlp = None
        self._patrones_boilerplate = [
            re.compile(p) for p in self.cfg_ingesta["patrones_boilerplate"]
        ]

    @property
    def nlp(self):
        if self._nlp is None:
            import spacy
            modelo = self.cfg_ingesta["spacy_model"]
            try:
                self._nlp = spacy.load(modelo)
            except OSError:
                logger.warning(f"Modelo {modelo} no encontrado. Descargando...")
                from spacy.cli import download
                download(modelo)
                self._nlp = spacy.load(modelo)
            logger.info(f"Modelo spaCy cargado: {modelo}")
        return self._nlp

    def procesar_documentos(self, documentos: list[Documento]) -> list[Documento]:
        logger.info(f"Preprocesando {len(documentos)} documentos...")
        for doc in documentos:
            self._procesar_uno(doc)
        n_oraciones = sum(len(d.oraciones) for d in documentos)
        n_fn = sum(len(d.frases_nominales) for d in documentos)
        logger.info(
            f"Preprocesamiento completo: {n_oraciones} oraciones, "
            f"{n_fn} frases nominales extraídas"
        )
        return documentos

    def _procesar_uno(self, doc: Documento):
        texto = self._eliminar_boilerplate(doc.texto_raw)
        texto = self._limpiar_texto(texto)
        doc.texto_limpio = texto

        spacy_doc = self.nlp(texto)

        min_len = self.cfg_ingesta["min_longitud_oracion"]
        max_len = self.cfg_ingesta["max_longitud_oracion"]

        doc.oraciones = []
        doc.tokens = []
        doc.frases_nominales = []

        for sent in spacy_doc.sents:
            texto_oracion = sent.text.strip()
            if len(texto_oracion) < min_len:
                continue
            if len(texto_oracion) > max_len:
                # Truncar oraciones muy largas
                texto_oracion = texto_oracion[:max_len]
            doc.oraciones.append(texto_oracion)
            doc.tokens.append([token.text for token in sent])

        # Frases nominales (noun chunks)
        for chunk in spacy_doc.noun_chunks:
            fn = chunk.text.strip()
            if len(fn) > 2 and not fn.isnumeric():
                doc.frases_nominales.append(fn)

        # Deduplicar frases nominales preservando orden
        vistas = set()
        fn_unicas = []
        for fn in doc.frases_nominales:
            fn_lower = fn.lower()
            if fn_lower not in vistas:
                vistas.add(fn_lower)
                fn_unicas.append(fn)
        doc.frases_nominales = fn_unicas

        doc.metadata["n_oraciones"] = len(doc.oraciones)
        doc.metadata["n_tokens"] = sum(len(t) for t in doc.tokens)
        doc.metadata["n_frases_nominales"] = len(doc.frases_nominales)

    def _eliminar_boilerplate(self, texto: str) -> str:
        lineas = texto.split("\n")
        lineas_limpias = []
        for linea in lineas:
            linea_strip = linea.strip()
            es_boilerplate = any(
                p.match(linea_strip) for p in self._patrones_boilerplate
            )
            if not es_boilerplate:
                lineas_limpias.append(linea)
        return "\n".join(lineas_limpias)

    def _limpiar_texto(self, texto: str) -> str:
        # Eliminar líneas vacías múltiples
        texto = re.sub(r"\n{3,}", "\n\n", texto)
        # Eliminar espacios múltiples
        texto = re.sub(r"[ \t]{2,}", " ", texto)
        # Eliminar espacios al inicio/final de líneas
        texto = "\n".join(l.strip() for l in texto.split("\n"))
        return texto.strip()
