"""
LegalNerFramework - Pipeline Principal
Bilingual NER system for EU legal documents (Spanish / English).

Uso:
    python main.py                              # Pipeline completo (default: es)
    python main.py --idioma en --documentos path/to/docs  # English docs
    python main.py --etapa ingesta              # Solo una etapa
    python main.py --config ruta.yaml           # Config personalizada

Etapas disponibles:
    ingesta, reglas, embeddings, llm, supervision, entrenamiento, hpo,
    bootstrapping, activo, descubrimiento, evaluacion, grafo, todo
"""
import argparse
import json
import logging
import sys
from pathlib import Path

# Agregar directorio raíz al path
sys.path.insert(0, str(Path(__file__).parent))

from config import cargar_config, obtener_idioma

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler("data/output/pipeline.log", mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger("main")


class PipelineNER:
    """Orquesta todos los módulos del framework de NER legal."""

    def __init__(
        self,
        config_path: str | None = None,
        idioma: str | None = None,
        documentos_dir: str | None = None,
    ):
        self.cfg = cargar_config(config_path)

        # Override language if provided via CLI
        if idioma:
            self.cfg["proyecto"]["idioma"] = idioma

        # Override documents directory if provided via CLI
        if documentos_dir:
            self.cfg["rutas"]["documentos_raw"] = documentos_dir

        self.idioma = obtener_idioma(self.cfg)
        logger.info(f"Language: {self.idioma}")

        # Inject language into all output paths so es/en results don't collide
        self._localizar_rutas()

        self.documentos = []
        self.entidades_reglas = []
        self.clusters = []
        self.etiquetas_llm = []
        self.dataset_silver = []
        self.entrenador = None

        # Path for persisted preprocessed documents
        self._ruta_documentos = Path(
            self.cfg["rutas"]["salida"]
        ) / f"preprocessed_documents_{self.idioma}.jsonl"

    # ------------------------------------------------------------------
    # Language-aware output paths
    # ------------------------------------------------------------------

    def _localizar_rutas(self):
        """Inject language code into all output file paths to avoid collisions."""
        lang = self.idioma

        def _inject(path_str: str) -> str:
            """'data/output/foo.json' → 'data/output/foo_es.json'"""
            p = Path(path_str)
            return str(p.parent / f"{p.stem}_{lang}{p.suffix}")

        # Module output paths
        self.cfg["reglas"]["salida"] = _inject(self.cfg["reglas"]["salida"])
        self.cfg["embeddings"]["salida"] = _inject(self.cfg["embeddings"]["salida"])
        self.cfg["llm"]["salida"] = _inject(self.cfg["llm"]["salida"])
        self.cfg["supervision_debil"]["salida"] = _inject(self.cfg["supervision_debil"]["salida"])
        self.cfg["entrenamiento"]["salida_modelo"] = _inject(self.cfg["entrenamiento"]["salida_modelo"]).rstrip("/")
        self.cfg["entrenamiento"]["salida_metricas"] = _inject(self.cfg["entrenamiento"]["salida_metricas"])
        self.cfg["entrenamiento"]["salida_dashboard_training"] = _inject(self.cfg["entrenamiento"]["salida_dashboard_training"])

        # HPO
        if "hpo" in self.cfg:
            self.cfg["hpo"]["salida"] = _inject(self.cfg["hpo"].get("salida", "data/output/hpo_report.json"))
            self.cfg["hpo"]["salida_dashboard"] = _inject(self.cfg["hpo"].get("salida_dashboard", "data/output/hpo_dashboard.html"))

        # Other modules
        if "bootstrapping" in self.cfg:
            self.cfg["bootstrapping"]["salida"] = _inject(self.cfg["bootstrapping"]["salida"])
        if "aprendizaje_activo" in self.cfg:
            self.cfg["aprendizaje_activo"]["salida"] = _inject(self.cfg["aprendizaje_activo"]["salida"])
        if "descubrimiento" in self.cfg:
            self.cfg["descubrimiento"]["salida"] = _inject(self.cfg["descubrimiento"]["salida"])
        if "evaluacion" in self.cfg:
            self.cfg["evaluacion"]["salida_reporte"] = _inject(self.cfg["evaluacion"]["salida_reporte"])
            self.cfg["evaluacion"]["salida_dashboard"] = _inject(self.cfg["evaluacion"]["salida_dashboard"])
        if "grafo" in self.cfg:
            self.cfg["grafo"]["salida"] = _inject(self.cfg["grafo"]["salida"])

        logger.info(f"Output paths localized for language: {lang}")

    # ------------------------------------------------------------------
    # Loading helpers — each stage can reload prior outputs from disk
    # ------------------------------------------------------------------

    def _cargar_documentos(self):
        """Load preprocessed documents from disk if not in memory."""
        if self.documentos:
            return
        from data_pipeline.data_loader import cargar_documentos
        self.documentos = cargar_documentos(self._ruta_documentos)

    def _cargar_entidades_reglas(self):
        """Load rule-based entities from disk if not in memory."""
        if self.entidades_reglas:
            return
        from entity_discovery.pattern_extractor import ExtractorPatrones
        extractor = ExtractorPatrones()
        self.entidades_reglas = extractor.cargar()

    def _cargar_clusters(self):
        """Load embedding clusters from disk if not in memory."""
        if self.clusters:
            return
        from entity_discovery.embedding_discovery import DescubridorEmbeddings
        descubridor = DescubridorEmbeddings()
        self.clusters = descubridor.cargar()

    def _cargar_etiquetas_llm(self):
        """Load LLM labels from disk if not in memory."""
        if self.etiquetas_llm:
            return
        from annotation.llm_labeler import ClasificadorLLM
        clasificador = ClasificadorLLM()
        self.etiquetas_llm = clasificador.cargar()

    def _cargar_silver(self):
        """Load silver dataset from disk if not in memory."""
        if self.dataset_silver:
            return
        from annotation.weak_supervision import MotorSupervisionDebil
        motor = MotorSupervisionDebil()
        self.dataset_silver = motor.cargar()

    # --- Módulo 1: Ingesta ---
    def etapa_ingesta(self):
        logger.info("=" * 60)
        logger.info("MÓDULO 1: INGESTA DE DOCUMENTOS")
        logger.info("=" * 60)

        from data_pipeline.data_loader import CargadorDocumentos, guardar_documentos
        from data_pipeline.preprocessing import Preprocesador

        cargador = CargadorDocumentos()
        self.documentos = cargador.cargar_todos()

        if not self.documentos:
            logger.warning(
                f"No se encontraron documentos en {self.cfg['rutas']['documentos_raw']}. "
                "Coloca archivos .txt en esa carpeta."
            )
            return

        preprocesador = Preprocesador()
        self.documentos = preprocesador.procesar_documentos(self.documentos)

        # Save preprocessed documents so later stages can load them
        guardar_documentos(self.documentos, self._ruta_documentos)

        total_oraciones = sum(len(d.oraciones) for d in self.documentos)
        total_fn = sum(len(d.frases_nominales) for d in self.documentos)
        logger.info(
            f"Ingesta completa: {len(self.documentos)} docs, "
            f"{total_oraciones} oraciones, {total_fn} frases nominales"
        )

    # --- Módulo 2: Reglas ---
    def etapa_reglas(self):
        logger.info("=" * 60)
        logger.info("MÓDULO 2: EXTRACCIÓN POR REGLAS")
        logger.info("=" * 60)

        self._cargar_documentos()
        if not self.documentos:
            logger.warning("No hay documentos. Ejecuta ingesta primero.")
            return

        from entity_discovery.pattern_extractor import ExtractorPatrones

        extractor = ExtractorPatrones()
        self.entidades_reglas = extractor.extraer_de_documentos(self.documentos)
        extractor.guardar(self.entidades_reglas)

    # --- Módulo 3: Embeddings ---
    def etapa_embeddings(self):
        logger.info("=" * 60)
        logger.info("MÓDULO 3: DESCUBRIMIENTO POR EMBEDDINGS")
        logger.info("=" * 60)

        self._cargar_documentos()
        if not self.documentos:
            logger.warning("No hay documentos. Ejecuta ingesta primero.")
            return

        from entity_discovery.embedding_discovery import DescubridorEmbeddings

        descubridor = DescubridorEmbeddings()
        self.clusters = descubridor.descubrir(self.documentos)
        descubridor.guardar(self.clusters)

    # --- Módulo 4: LLM ---
    def etapa_llm(self):
        logger.info("=" * 60)
        logger.info("MÓDULO 4: CLASIFICACIÓN LLM")
        logger.info("=" * 60)

        self._cargar_entidades_reglas()
        if not self.entidades_reglas:
            logger.warning("No hay entidades candidatas. Ejecuta reglas primero.")
            return

        from annotation.llm_labeler import ClasificadorLLM

        clasificador = ClasificadorLLM()
        self.etiquetas_llm = clasificador.clasificar_entidades(self.entidades_reglas)
        clasificador.guardar(self.etiquetas_llm)

    # --- Módulo 5: Supervisión Débil ---
    def etapa_supervision(self):
        logger.info("=" * 60)
        logger.info("MÓDULO 5: SUPERVISIÓN DÉBIL")
        logger.info("=" * 60)

        self._cargar_documentos()
        self._cargar_entidades_reglas()
        self._cargar_clusters()
        self._cargar_etiquetas_llm()

        from annotation.weak_supervision import MotorSupervisionDebil

        motor = MotorSupervisionDebil()
        self.dataset_silver = motor.agregar(
            self.entidades_reglas,
            self.etiquetas_llm,
            self.clusters,
            self.documentos,
        )
        motor.guardar(self.dataset_silver)

    # --- Módulo 6: Entrenamiento ---
    def etapa_entrenamiento(self):
        logger.info("=" * 60)
        logger.info("MÓDULO 6: ENTRENAMIENTO NER")
        logger.info("=" * 60)

        self._cargar_silver()
        if not self.dataset_silver:
            logger.warning("No hay dataset silver. Ejecuta las etapas previas primero.")
            return

        from training.ner_trainer import EntrenadorNER

        self.entrenador = EntrenadorNER()
        self.entrenador.preparar_etiquetas(self.dataset_silver)
        ds_dict = self.entrenador.preparar_datos(self.dataset_silver)
        metricas = self.entrenador.entrenar(ds_dict)

        logger.info(f"Entrenamiento completo. Métricas test: {metricas.get('test', {})}")

    # --- HPO: Hyperparameter Optimization ---
    def etapa_hpo(self):
        logger.info("=" * 60)
        logger.info("HYPERPARAMETER OPTIMIZATION (Optuna)")
        logger.info("=" * 60)

        self._cargar_silver()
        if not self.dataset_silver:
            logger.warning("No hay dataset silver. Ejecuta las etapas previas primero.")
            return

        from training.hyperparameter_optimizer import HyperparameterOptimizer

        optimizer = HyperparameterOptimizer()
        report = optimizer.optimizar(self.dataset_silver)

        logger.info(
            f"HPO completo. Mejor F1: {report.best_val_f1:.4f} — "
            f"Params: {report.best_params}"
        )

    # --- Módulo 7: Bootstrapping ---
    def etapa_bootstrapping(self):
        logger.info("=" * 60)
        logger.info("MÓDULO 7: BOOTSTRAPPING ITERATIVO")
        logger.info("=" * 60)

        from bootstrapping.bootstrap_loop import BucleBootstrap

        if self.entrenador is None:
            logger.warning("No hay modelo entrenado. Ejecuta entrenamiento primero.")
            return

        self._cargar_documentos()
        self._cargar_silver()

        # Textos sin etiquetar = oraciones de los documentos
        textos_sin_etiquetar = []
        textos_etiquetados = {m.text for m in self.dataset_silver}
        for doc in self.documentos:
            for oracion in doc.oraciones:
                if oracion not in textos_etiquetados:
                    textos_sin_etiquetar.append(oracion)

        if not textos_sin_etiquetar:
            logger.info("No quedan textos sin etiquetar para bootstrapping.")
            return

        bucle = BucleBootstrap()
        self.dataset_silver, historial = bucle.ejecutar(
            self.dataset_silver, textos_sin_etiquetar, self.entrenador
        )

    # --- Módulo 8: Aprendizaje Activo ---
    def etapa_activo(self):
        logger.info("=" * 60)
        logger.info("MÓDULO 8: APRENDIZAJE ACTIVO")
        logger.info("=" * 60)

        from bootstrapping.active_learning import SelectorActivo

        if self.entrenador is None:
            logger.warning("No hay modelo entrenado.")
            return

        self._cargar_silver()
        textos = [m.text for m in self.dataset_silver[:200]]
        selector = SelectorActivo()
        candidatos = selector.seleccionar(textos, self.entrenador)
        selector.guardar(candidatos)

    # --- Módulo 9: Descubrimiento de Entidades ---
    def etapa_descubrimiento(self):
        logger.info("=" * 60)
        logger.info("MÓDULO 9: DESCUBRIMIENTO DE NUEVOS TIPOS")
        logger.info("=" * 60)

        self._cargar_clusters()

        from ontology.entity_discovery import DescubridorEntidades
        from ontology.ontology_expansion import ExpansorOntologia

        descubridor = DescubridorEntidades()
        nuevos_tipos = descubridor.descubrir_nuevos_tipos(self.clusters)
        descubridor.guardar(nuevos_tipos)

        if nuevos_tipos:
            expansor = ExpansorOntologia()
            propuestas = expansor.expandir(nuevos_tipos, auto_aplicar=False)
            logger.info(f"Propuestas de expansión: {len(propuestas)}")
            for p in propuestas:
                logger.info(f"  -> {p['etiqueta']}: {p['descripcion'][:80]}")

    # --- Módulo 10: Evaluación ---
    def etapa_evaluacion(self):
        logger.info("=" * 60)
        logger.info("MÓDULO 10: EVALUACIÓN")
        logger.info("=" * 60)

        self._cargar_silver()

        from evaluation.evaluation_runner import EjecutorEvaluacion

        if not self.dataset_silver:
            logger.warning("No hay dataset para evaluar.")
            return

        # Usar dataset silver como referencia (auto-evaluación)
        dataset_dicts = [
            {"text": m.text, "entities": m.entities, "doc_id": m.doc_id}
            for m in self.dataset_silver
        ]

        evaluador = EjecutorEvaluacion()

        # Si hay modelo, evaluar predicciones vs silver
        if self.entrenador:
            textos = [m.text for m in self.dataset_silver]
            predicciones_raw = self.entrenador.predecir(textos)
            predicciones = [p["entities"] for p in predicciones_raw]
            referencias = [m.entities for m in self.dataset_silver]
            reporte = evaluador.evaluar_completo(predicciones, referencias, dataset_dicts)
        else:
            # Solo diagnóstico del dataset
            reporte = evaluador.evaluar_completo([], [], dataset_dicts)

    # --- Módulo 11: Grafo de Conocimiento ---
    def etapa_grafo(self):
        logger.info("=" * 60)
        logger.info("MÓDULO 11: GRAFO DE CONOCIMIENTO")
        logger.info("=" * 60)

        self._cargar_silver()

        from knowledge_graph.entity_graph_builder import ConstructorGrafo

        if not self.dataset_silver:
            logger.warning("No hay dataset para construir el grafo.")
            return

        dataset_dicts = [
            {"text": m.text, "entities": m.entities, "doc_id": m.doc_id}
            for m in self.dataset_silver
        ]

        constructor = ConstructorGrafo()
        grafo = constructor.construir(dataset_dicts)
        constructor.guardar(grafo)

    # --- Pipeline Completo ---
    def ejecutar_todo(self):
        logger.info("*" * 60)
        logger.info("LEGAL NER RESEARCH FRAMEWORK - PIPELINE COMPLETO")
        logger.info("*" * 60)

        self.etapa_ingesta()

        if not self.documentos:
            logger.error("Sin documentos. Pipeline detenido.")
            return

        self.etapa_reglas()
        self.etapa_embeddings()

        # LLM es opcional (requiere API key)
        try:
            self.etapa_llm()
        except Exception as e:
            logger.warning(f"Etapa LLM omitida: {e}")

        self.etapa_supervision()
        self.etapa_descubrimiento()

        if self.dataset_silver:
            self.etapa_entrenamiento()

            for etapa_nombre, etapa_fn in [
                ("bootstrapping", self.etapa_bootstrapping),
                ("aprendizaje activo", self.etapa_activo),
                ("evaluación", self.etapa_evaluacion),
                ("grafo", self.etapa_grafo),
            ]:
                try:
                    etapa_fn()
                except Exception as e:
                    logger.warning(f"Etapa {etapa_nombre} falló: {e}")
        else:
            logger.warning("No se generó dataset silver. Etapas de entrenamiento omitidas.")

        logger.info("*" * 60)
        logger.info("PIPELINE COMPLETO")
        logger.info("*" * 60)


# --- Mapa de etapas ---
ETAPAS = {
    "ingesta": "etapa_ingesta",
    "reglas": "etapa_reglas",
    "embeddings": "etapa_embeddings",
    "llm": "etapa_llm",
    "supervision": "etapa_supervision",
    "entrenamiento": "etapa_entrenamiento",
    "hpo": "etapa_hpo",
    "bootstrapping": "etapa_bootstrapping",
    "activo": "etapa_activo",
    "descubrimiento": "etapa_descubrimiento",
    "evaluacion": "etapa_evaluacion",
    "grafo": "etapa_grafo",
    "todo": "ejecutar_todo",
}


def main():
    parser = argparse.ArgumentParser(
        description="Legal NER Research Framework - Bilingual NER pipeline for EU legal documents"
    )
    parser.add_argument(
        "--etapa",
        choices=list(ETAPAS.keys()),
        default="todo",
        help="Etapa del pipeline a ejecutar (default: todo)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Ruta al archivo de configuración YAML",
    )
    parser.add_argument(
        "--idioma", "--lang",
        choices=["es", "en"],
        default=None,
        help="Language of the documents: 'es' (Spanish) or 'en' (English). Overrides config.",
    )
    parser.add_argument(
        "--documentos", "--docs",
        type=str,
        default=None,
        help="Path to directory containing raw .txt documents. Overrides config.",
    )
    args = parser.parse_args()

    # Asegurar directorio de salida
    Path("data/output").mkdir(parents=True, exist_ok=True)

    pipeline = PipelineNER(
        config_path=args.config,
        idioma=args.idioma,
        documentos_dir=args.documentos,
    )
    metodo = getattr(pipeline, ETAPAS[args.etapa])
    metodo()


if __name__ == "__main__":
    main()
