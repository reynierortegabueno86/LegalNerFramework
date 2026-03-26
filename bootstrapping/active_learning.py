"""
Módulo 8 - Aprendizaje Activo
Identifica predicciones inciertas para anotación humana.
"""
import json
import logging
from dataclasses import dataclass, asdict
from pathlib import Path

from config import cargar_config
from training.ner_trainer import EntrenadorNER

logger = logging.getLogger(__name__)


@dataclass
class CandidatoAnotacion:
    texto: str
    entidad: str
    etiqueta_predicha: str
    confianza: float
    inicio: int
    fin: int
    razon: str


class SelectorActivo:
    def __init__(self):
        cfg = cargar_config()
        self.cfg = cfg["aprendizaje_activo"]
        self.confianza_min = self.cfg["confianza_min"]
        self.confianza_max = self.cfg["confianza_max"]
        self.max_muestras = self.cfg["max_muestras"]
        self.ruta_salida = Path(self.cfg["salida"])

    def seleccionar(
        self, textos: list[str], entrenador: EntrenadorNER
    ) -> list[CandidatoAnotacion]:
        """Identifica predicciones con incertidumbre alta."""
        predicciones = entrenador.predecir(textos)

        candidatos = []
        for pred in predicciones:
            for ent in pred["entities"]:
                score = ent["score"]
                if self.confianza_min < score < self.confianza_max:
                    candidatos.append(
                        CandidatoAnotacion(
                            texto=pred["text"],
                            entidad=ent["word"],
                            etiqueta_predicha=ent["label"],
                            confianza=score,
                            inicio=ent["start"],
                            fin=ent["end"],
                            razon=f"Confianza en zona de incertidumbre: {score:.3f}",
                        )
                    )

        # Ordenar por incertidumbre (más cercano a 0.5 primero)
        candidatos.sort(key=lambda c: abs(c.confianza - 0.5))

        # Limitar
        candidatos = candidatos[: self.max_muestras]

        logger.info(
            f"Aprendizaje activo: {len(candidatos)} candidatos para anotación "
            f"(banda de confianza: {self.confianza_min}-{self.confianza_max})"
        )
        return candidatos

    def guardar(self, candidatos: list[CandidatoAnotacion]):
        self.ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        datos = [asdict(c) for c in candidatos]
        with open(self.ruta_salida, "w", encoding="utf-8") as f:
            json.dump(datos, f, ensure_ascii=False, indent=2)
        logger.info(f"Guardados {len(candidatos)} candidatos en {self.ruta_salida}")
