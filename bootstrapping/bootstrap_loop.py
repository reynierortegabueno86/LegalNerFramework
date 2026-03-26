"""
Módulo 7 - Bootstrapping Iterativo
Mejora el dataset automáticamente mediante ciclos de predicción y reentrenamiento.
"""
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

from config import cargar_config
from annotation.weak_supervision import MuestraDataset
from training.ner_trainer import EntrenadorNER

logger = logging.getLogger(__name__)


@dataclass
class RegistroBootstrap:
    iteracion: int
    muestras_antes: int
    muestras_nuevas: int
    muestras_despues: int
    metricas: dict = field(default_factory=dict)
    umbral_usado: float = 0.0


class BucleBootstrap:
    def __init__(self):
        cfg = cargar_config()
        self.cfg = cfg["bootstrapping"]
        self.max_iteraciones = self.cfg["max_iteraciones"]
        self.umbral_confianza = self.cfg["umbral_confianza"]
        self.min_nuevas = self.cfg["min_nuevas_entidades"]
        self.ruta_log = Path(self.cfg["salida"])

    def ejecutar(
        self,
        dataset_inicial: list[MuestraDataset],
        textos_sin_etiquetar: list[str],
        entrenador: EntrenadorNER,
    ) -> tuple[list[MuestraDataset], list[RegistroBootstrap]]:
        """Ejecuta el bucle de bootstrapping iterativo."""
        dataset = list(dataset_inicial)
        historial = []

        logger.info(
            f"Iniciando bootstrapping: {len(dataset)} muestras iniciales, "
            f"max {self.max_iteraciones} iteraciones"
        )

        for iteracion in range(1, self.max_iteraciones + 1):
            logger.info(f"--- Iteración {iteracion}/{self.max_iteraciones} ---")

            # 1. Preparar y entrenar
            entrenador.preparar_etiquetas(dataset)
            ds_dict = entrenador.preparar_datos(dataset)
            metricas = entrenador.entrenar(ds_dict)

            # 2. Predecir en textos sin etiquetar
            predicciones = entrenador.predecir(textos_sin_etiquetar)

            # 3. Filtrar predicciones de alta confianza
            nuevas_muestras = self._filtrar_alta_confianza(predicciones)

            registro = RegistroBootstrap(
                iteracion=iteracion,
                muestras_antes=len(dataset),
                muestras_nuevas=len(nuevas_muestras),
                muestras_despues=len(dataset) + len(nuevas_muestras),
                metricas=metricas,
                umbral_usado=self.umbral_confianza,
            )
            historial.append(registro)

            logger.info(
                f"Iteración {iteracion}: +{len(nuevas_muestras)} muestras nuevas"
            )

            # 4. Verificar convergencia
            if len(nuevas_muestras) < self.min_nuevas:
                logger.info(
                    f"Convergencia alcanzada: solo {len(nuevas_muestras)} "
                    f"nuevas muestras (mínimo: {self.min_nuevas})"
                )
                break

            # 5. Agregar al dataset y eliminar de sin etiquetar
            dataset.extend(nuevas_muestras)
            textos_usados = {m.text for m in nuevas_muestras}
            textos_sin_etiquetar = [
                t for t in textos_sin_etiquetar if t not in textos_usados
            ]

        self._guardar_log(historial)
        return dataset, historial

    def _filtrar_alta_confianza(
        self, predicciones: list[dict]
    ) -> list[MuestraDataset]:
        muestras = []
        for pred in predicciones:
            entidades_confiables = [
                {"start": e["start"], "end": e["end"], "label": e["label"]}
                for e in pred["entities"]
                if e["score"] >= self.umbral_confianza
            ]
            if entidades_confiables:
                muestras.append(
                    MuestraDataset(
                        text=pred["text"],
                        entities=entidades_confiables,
                    )
                )
        return muestras

    def _guardar_log(self, historial: list[RegistroBootstrap]):
        self.ruta_log.parent.mkdir(parents=True, exist_ok=True)
        datos = []
        for r in historial:
            datos.append({
                "iteracion": r.iteracion,
                "muestras_antes": r.muestras_antes,
                "muestras_nuevas": r.muestras_nuevas,
                "muestras_despues": r.muestras_despues,
                "umbral_usado": r.umbral_usado,
                "metricas": r.metricas,
            })
        with open(self.ruta_log, "w", encoding="utf-8") as f:
            json.dump(datos, f, ensure_ascii=False, indent=2)
        logger.info(f"Log de bootstrapping guardado en {self.ruta_log}")
