"""
Módulo 4 - Clasificador LLM de Entidades
Usa un LLM para clasificar candidatos de entidades con contexto.
"""
import json
import logging
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path

from config import cargar_config, obtener_idioma
from entity_discovery.pattern_extractor import EntidadCandidata

logger = logging.getLogger(__name__)


@dataclass
class EtiquetaLLM:
    texto_entidad: str
    oracion: str
    etiqueta_original: str
    etiqueta_llm: str
    confianza: float
    razonamiento: str
    doc_id: str
    inicio: int
    fin: int


PROMPT_CLASIFICACION_ES = """Eres un experto en derecho de la Unión Europea y procesamiento de lenguaje natural.

Tu tarea es clasificar la siguiente entidad extraída de un documento legal de la UE en español.

ONTOLOGÍA DE ENTIDADES:
{ontologia}

ENTIDAD: "{entidad}"
CONTEXTO (oración): "{contexto}"
ETIQUETA SUGERIDA: {etiqueta_sugerida}

Responde EXCLUSIVAMENTE en formato JSON con esta estructura:
{{
  "etiqueta": "TIPO_ENTIDAD",
  "confianza": 0.0-1.0,
  "razonamiento": "explicación breve"
}}

Si la entidad no corresponde a ningún tipo de la ontología, usa "UNKNOWN".
Si la confianza es menor a 0.5, indica "UNKNOWN" como etiqueta.
"""

PROMPT_CLASIFICACION_EN = """You are an expert in European Union law and natural language processing.

Your task is to classify the following entity extracted from an EU legal document in English.

ENTITY ONTOLOGY:
{ontologia}

ENTITY: "{entidad}"
CONTEXT (sentence): "{contexto}"
SUGGESTED LABEL: {etiqueta_sugerida}

Respond EXCLUSIVELY in JSON format with this structure:
{{
  "etiqueta": "ENTITY_TYPE",
  "confianza": 0.0-1.0,
  "razonamiento": "brief explanation"
}}

If the entity does not match any type in the ontology, use "UNKNOWN".
If confidence is below 0.5, use "UNKNOWN" as the label.
"""

PROMPT_REGISTRY = {
    "es": PROMPT_CLASIFICACION_ES,
    "en": PROMPT_CLASIFICACION_EN,
}


class ClasificadorLLM:
    def __init__(self):
        cfg = cargar_config()
        self.idioma = obtener_idioma(cfg)
        self.cfg_llm = cfg["llm"]
        self.ontologia = cfg["ontologia"]["tipos"]
        self.ruta_salida = Path(self.cfg_llm["salida"])
        self._cliente = None

        # LLM response cache
        cache_cfg = self.cfg_llm.get("cache", {})
        self._cache = None
        if cache_cfg.get("habilitado", False):
            from annotation.llm_cache import LLMCache
            self._cache = LLMCache(
                modo=cache_cfg.get("modo", "exact"),
                umbral_similitud=cache_cfg.get("umbral_similitud", 0.95),
            )

    @property
    def cliente(self):
        if self._cliente is None:
            self._cliente = self._crear_cliente()
        return self._cliente

    def _crear_cliente(self):
        proveedor = self.cfg_llm["proveedor"]

        api_key = self.cfg_llm.get("api_key") or None
        base_url = self.cfg_llm.get("base_url") or None

        if proveedor == "openai":
            key = api_key or os.environ.get("OPENAI_API_KEY")
            if not key:
                raise RuntimeError(
                    "OPENAI_API_KEY no configurada. Establece la variable de entorno "
                    "o añade 'api_key' en la sección llm del config.yaml."
                )
            from openai import OpenAI
            kwargs = {"api_key": key}
            if base_url:
                kwargs["base_url"] = base_url
            return OpenAI(**kwargs)
        elif proveedor == "anthropic":
            key = api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise RuntimeError(
                    "ANTHROPIC_API_KEY no configurada. Establece la variable de entorno "
                    "o añade 'api_key' en la sección llm del config.yaml."
                )
            import anthropic
            return anthropic.Anthropic(api_key=key)
        elif proveedor == "local":
            from openai import OpenAI
            return OpenAI(
                base_url=base_url or "http://localhost:11434/v1",
                api_key=api_key or "local",
            )
        else:
            raise ValueError(f"Proveedor LLM no soportado: {proveedor}")

    def clasificar_entidades(
        self, entidades: list[EntidadCandidata]
    ) -> list[EtiquetaLLM]:
        resultados = []
        batch_size = self.cfg_llm["batch_size"]
        total = len(entidades)
        errores_consecutivos = 0
        max_errores_consecutivos = 5

        logger.info(f"Clasificando {total} entidades con LLM ({self.cfg_llm['modelo']})")

        ontologia_str = self._formatear_ontologia()

        for i in range(0, total, batch_size):
            lote = entidades[i : i + batch_size]
            for entidad in lote:
                resultado = self._clasificar_una(entidad, ontologia_str)
                if resultado:
                    resultados.append(resultado)
                    errores_consecutivos = 0
                else:
                    errores_consecutivos += 1
                    if errores_consecutivos >= max_errores_consecutivos:
                        logger.error(
                            f"Demasiados errores consecutivos ({max_errores_consecutivos}). "
                            "Abortando clasificación LLM."
                        )
                        return resultados

            logger.info(f"Progreso: {min(i + batch_size, total)}/{total}")

        logger.info(f"Clasificadas {len(resultados)} entidades con LLM")
        if self._cache is not None:
            stats = self._cache.stats()
            logger.info(f"LLM cache stats: {stats['total_entries']} entries cached")
        return resultados

    def _clasificar_una(
        self, entidad: EntidadCandidata, ontologia_str: str
    ) -> EtiquetaLLM | None:
        prompt_template = PROMPT_REGISTRY.get(self.idioma, PROMPT_CLASIFICACION_ES)
        prompt = prompt_template.format(
            ontologia=ontologia_str,
            entidad=entidad.texto,
            contexto=entidad.oracion[:500],
            etiqueta_sugerida=entidad.etiqueta,
        )

        for intento in range(self.cfg_llm["max_reintentos"]):
            try:
                respuesta = self._llamar_llm(prompt)
                datos = self._parsear_respuesta(respuesta)

                return EtiquetaLLM(
                    texto_entidad=entidad.texto,
                    oracion=entidad.oracion,
                    etiqueta_original=entidad.etiqueta,
                    etiqueta_llm=datos["etiqueta"],
                    confianza=float(datos["confianza"]),
                    razonamiento=datos.get("razonamiento", ""),
                    doc_id=entidad.doc_id,
                    inicio=entidad.inicio,
                    fin=entidad.fin,
                )
            except Exception as e:
                logger.warning(
                    f"Error clasificando '{entidad.texto}' (intento {intento + 1}): {e}"
                )
                time.sleep(1)

        return None

    def _llamar_llm(self, prompt: str) -> str:
        modelo = self.cfg_llm["modelo"]

        # Check cache first
        if self._cache is not None:
            cached = self._cache.get(modelo, prompt)
            if cached is not None:
                return cached

        # Call the LLM
        proveedor = self.cfg_llm["proveedor"]

        if proveedor in ("openai", "local"):
            kwargs = {
                "model": modelo,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.cfg_llm["temperatura"],
            }
            # Modelos nuevos de OpenAI usan max_completion_tokens
            try:
                kwargs["max_completion_tokens"] = self.cfg_llm["max_tokens"]
                resp = self.cliente.chat.completions.create(**kwargs)
            except Exception:
                del kwargs["max_completion_tokens"]
                kwargs["max_tokens"] = self.cfg_llm["max_tokens"]
                resp = self.cliente.chat.completions.create(**kwargs)
            respuesta = resp.choices[0].message.content

        elif proveedor == "anthropic":
            resp = self.cliente.messages.create(
                model=modelo,
                max_tokens=self.cfg_llm["max_tokens"],
                messages=[{"role": "user", "content": prompt}],
            )
            respuesta = resp.content[0].text
        else:
            raise ValueError(f"Proveedor LLM no soportado: {proveedor}")

        # Store in cache
        if self._cache is not None:
            self._cache.put(modelo, prompt, respuesta)

        return respuesta

    def _parsear_respuesta(self, texto: str) -> dict:
        texto = texto.strip()
        # Buscar JSON en la respuesta
        inicio = texto.find("{")
        fin = texto.rfind("}") + 1
        if inicio >= 0 and fin > inicio:
            return json.loads(texto[inicio:fin])
        raise ValueError(f"No se encontró JSON en la respuesta: {texto[:200]}")

    def _formatear_ontologia(self) -> str:
        lineas = []
        for tipo, info in self.ontologia.items():
            # Support both bilingual (nested) and flat ontology formats
            if self.idioma in info:
                lang_info = info[self.idioma]
            else:
                lang_info = info
            ejemplos = ", ".join(lang_info["ejemplos"][:3])
            lineas.append(f"- {tipo}: {lang_info['descripcion']} (e.g.: {ejemplos})")
        return "\n".join(lineas)

    def guardar(self, etiquetas: list[EtiquetaLLM]):
        self.ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        datos = [asdict(e) for e in etiquetas]
        with open(self.ruta_salida, "w", encoding="utf-8") as f:
            json.dump(datos, f, ensure_ascii=False, indent=2)
        logger.info(f"Guardadas {len(etiquetas)} etiquetas LLM en {self.ruta_salida}")

    def cargar(self) -> list[EtiquetaLLM]:
        """Load LLM labels from saved JSON file."""
        if not self.ruta_salida.exists():
            return []
        with open(self.ruta_salida, "r", encoding="utf-8") as f:
            datos = json.load(f)
        etiquetas = [
            EtiquetaLLM(
                texto_entidad=d["texto_entidad"], oracion=d["oracion"],
                etiqueta_original=d["etiqueta_original"],
                etiqueta_llm=d["etiqueta_llm"],
                confianza=d["confianza"], razonamiento=d["razonamiento"],
                doc_id=d["doc_id"], inicio=d["inicio"], fin=d["fin"],
            )
            for d in datos
        ]
        logger.info(f"Cargadas {len(etiquetas)} etiquetas LLM desde {self.ruta_salida}")
        return etiquetas
