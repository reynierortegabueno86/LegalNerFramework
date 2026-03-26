"""
Módulo 6 - Entrenamiento del Modelo NER
Entrena un modelo transformer para NER usando HuggingFace Transformers.
"""
import json
import logging
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
)
from seqeval.metrics import (
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)

from config import cargar_config, obtener_idioma, resolver_config_idioma
from annotation.weak_supervision import MuestraDataset
from training.training_monitor import TrainingMonitorCallback, generate_training_dashboard

logger = logging.getLogger(__name__)


class EntrenadorNER:
    def __init__(self):
        cfg = cargar_config()
        idioma = obtener_idioma(cfg)
        self.cfg = resolver_config_idioma(cfg["entrenamiento"], idioma)
        self.ruta_modelo = Path(self.cfg["salida_modelo"])
        self.ruta_metricas = Path(self.cfg["salida_metricas"])
        self.ruta_dashboard = Path(
            self.cfg.get(
                "salida_dashboard_training", "data/output/training_dashboard.html"
            )
        )
        self.etiqueta2id = {}
        self.id2etiqueta = {}
        self.tokenizer = None
        self.modelo = None
        self._monitor = TrainingMonitorCallback()

    def preparar_etiquetas(self, dataset: list[MuestraDataset]):
        """Construye el mapeo de etiquetas BIO."""
        etiquetas_unicas = set()
        for muestra in dataset:
            for ent in muestra.entities:
                etiquetas_unicas.add(ent["label"])

        etiquetas_bio = ["O"]
        for etiq in sorted(etiquetas_unicas):
            etiquetas_bio.append(f"B-{etiq}")
            etiquetas_bio.append(f"I-{etiq}")

        self.etiqueta2id = {e: i for i, e in enumerate(etiquetas_bio)}
        self.id2etiqueta = {i: e for e, i in self.etiqueta2id.items()}

        logger.info(
            f"Etiquetas BIO: {len(etiquetas_bio)} "
            f"({len(etiquetas_unicas)} tipos de entidad)"
        )

    def preparar_datos(
        self, dataset: list[MuestraDataset]
    ) -> DatasetDict:
        """Convierte el dataset silver a formato HuggingFace con tokenización."""
        self.tokenizer = AutoTokenizer.from_pretrained(self.cfg["modelo_base"])

        registros = []
        for muestra in dataset:
            tokens, etiquetas = self._alinear_etiquetas(muestra)
            if tokens and etiquetas:
                registros.append({"tokens": tokens, "ner_tags": etiquetas})

        if not registros:
            raise ValueError("No se generaron registros de entrenamiento")

        ds = Dataset.from_list(registros)

        # Dividir en train/val/test
        train_size = self.cfg["train_split"]
        val_size = self.cfg["val_split"]

        ds_split = ds.train_test_split(test_size=1 - train_size, seed=42)
        remaining = ds_split["test"].train_test_split(
            test_size=val_size / (1 - train_size), seed=42
        )

        ds_dict = DatasetDict(
            {
                "train": ds_split["train"],
                "validation": remaining["test"],
                "test": remaining["train"],
            }
        )

        # Tokenizar
        ds_dict = ds_dict.map(
            self._tokenizar_y_alinear,
            batched=True,
            remove_columns=["tokens", "ner_tags"],
        )

        logger.info(
            f"Datos preparados - Train: {len(ds_dict['train'])}, "
            f"Val: {len(ds_dict['validation'])}, Test: {len(ds_dict['test'])}"
        )
        return ds_dict

    def _alinear_etiquetas(self, muestra: MuestraDataset) -> tuple[list, list]:
        """Convierte span annotations a token-level BIO tags."""
        texto = muestra.text
        # Tokenización simple por espacios para pre-alineación
        tokens = texto.split()
        etiquetas = ["O"] * len(tokens)

        # Calcular offsets de cada token
        offsets = []
        pos = 0
        for token in tokens:
            inicio = texto.find(token, pos)
            if inicio == -1:
                inicio = pos
            offsets.append((inicio, inicio + len(token)))
            pos = inicio + len(token)

        # Asignar etiquetas BIO
        for ent in muestra.entities:
            ent_start = ent["start"]
            ent_end = ent["end"]
            label = ent["label"]
            es_inicio = True

            for i, (tok_start, tok_end) in enumerate(offsets):
                if tok_start >= ent_start and tok_end <= ent_end:
                    if es_inicio:
                        etiquetas[i] = f"B-{label}"
                        es_inicio = False
                    else:
                        etiquetas[i] = f"I-{label}"
                elif tok_start < ent_end and tok_end > ent_start:
                    # Solapamiento parcial
                    if es_inicio:
                        etiquetas[i] = f"B-{label}"
                        es_inicio = False
                    else:
                        etiquetas[i] = f"I-{label}"

        # Convertir a IDs
        etiquetas_id = [self.etiqueta2id.get(e, 0) for e in etiquetas]
        return tokens, etiquetas_id

    def _tokenizar_y_alinear(self, ejemplos):
        """Tokeniza con el tokenizer del transformer y alinea etiquetas."""
        tokenized = self.tokenizer(
            ejemplos["tokens"],
            truncation=True,
            is_split_into_words=True,
            max_length=self.cfg["max_length"],
            padding=False,
        )

        labels = []
        for i, label_ids in enumerate(ejemplos["ner_tags"]):
            word_ids = tokenized.word_ids(batch_index=i)
            prev_word_id = None
            label_alineados = []

            for word_id in word_ids:
                if word_id is None:
                    label_alineados.append(-100)
                elif word_id != prev_word_id:
                    label_alineados.append(label_ids[word_id])
                else:
                    # Para sub-tokens, usar I- si el original era B-
                    original = label_ids[word_id]
                    if original > 0 and self.id2etiqueta.get(original, "").startswith("B-"):
                        tipo = self.id2etiqueta[original][2:]
                        label_alineados.append(self.etiqueta2id.get(f"I-{tipo}", original))
                    else:
                        label_alineados.append(original)
                prev_word_id = word_id

            labels.append(label_alineados)

        tokenized["labels"] = labels
        return tokenized

    def entrenar(self, ds_dict: DatasetDict) -> dict:
        """Entrena el modelo NER."""
        n_etiquetas = len(self.etiqueta2id)

        self.modelo = AutoModelForTokenClassification.from_pretrained(
            self.cfg["modelo_base"],
            num_labels=n_etiquetas,
            id2label=self.id2etiqueta,
            label2id=self.etiqueta2id,
        )

        args = TrainingArguments(
            output_dir=str(self.ruta_modelo),
            num_train_epochs=self.cfg["epochs"],
            per_device_train_batch_size=self.cfg["batch_size"],
            per_device_eval_batch_size=self.cfg["batch_size"] * 2,
            learning_rate=self.cfg["learning_rate"],
            warmup_steps=int(self.cfg["warmup_ratio"] * self.cfg["epochs"] * 10),
            weight_decay=self.cfg["weight_decay"],
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            save_total_limit=2,
            logging_steps=50,
            report_to="none",  # Se integrará con MLflow por separado
            fp16=torch.cuda.is_available() and not torch.backends.mps.is_available(),
        )

        data_collator = DataCollatorForTokenClassification(tokenizer=self.tokenizer)

        trainer = Trainer(
            model=self.modelo,
            args=args,
            train_dataset=ds_dict["train"],
            eval_dataset=ds_dict["validation"],
            data_collator=data_collator,
            processing_class=self.tokenizer,
            compute_metrics=self._calcular_metricas,
            callbacks=[
                EarlyStoppingCallback(
                    early_stopping_patience=self.cfg["early_stopping_patience"]
                ),
                self._monitor,
            ],
        )

        logger.info("Iniciando entrenamiento NER...")
        resultado = trainer.train()

        # Evaluar en test
        metricas_test = trainer.evaluate(ds_dict["test"])

        # Guardar modelo
        trainer.save_model(str(self.ruta_modelo))
        self.tokenizer.save_pretrained(str(self.ruta_modelo))

        # Guardar mapeo de etiquetas
        with open(self.ruta_modelo / "label_map.json", "w") as f:
            json.dump(
                {"label2id": self.etiqueta2id, "id2label": self.id2etiqueta},
                f,
                ensure_ascii=False,
                indent=2,
            )

        metricas = {
            "train": {
                "loss": resultado.training_loss,
                "global_step": resultado.global_step,
            },
            "test": metricas_test,
        }

        self._guardar_metricas(metricas)

        # Generate timestamped training monitor dashboard
        from datetime import datetime
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        monitor_data = self._monitor.get_data()

        # Save versioned data + dashboard
        monitor_json_path = self.ruta_metricas.parent / f"training_monitor_{ts}.json"
        with open(monitor_json_path, "w", encoding="utf-8") as f:
            json.dump(monitor_data, f, ensure_ascii=False, indent=2, default=str)

        dashboard_path = self.ruta_dashboard.parent / f"training_dashboard_{ts}.html"
        generate_training_dashboard(monitor_data, dashboard_path)

        # Also write a "latest" symlink-style copy for convenience
        generate_training_dashboard(monitor_data, self.ruta_dashboard)

        logger.info(f"Entrenamiento completo. Modelo guardado en {self.ruta_modelo}")
        return metricas

    def _calcular_metricas(self, eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=2)

        pred_tags = []
        true_tags = []

        for pred, label in zip(predictions, labels):
            pred_sent = []
            true_sent = []
            for p, l in zip(pred, label):
                if l != -100:
                    pred_sent.append(self.id2etiqueta.get(p, "O"))
                    true_sent.append(self.id2etiqueta.get(l, "O"))
            pred_tags.append(pred_sent)
            true_tags.append(true_sent)

        return {
            "precision": precision_score(true_tags, pred_tags),
            "recall": recall_score(true_tags, pred_tags),
            "f1": f1_score(true_tags, pred_tags),
        }

    def _guardar_metricas(self, metricas: dict):
        self.ruta_metricas.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ruta_metricas, "w", encoding="utf-8") as f:
            json.dump(metricas, f, ensure_ascii=False, indent=2)

    def predecir(self, textos: list[str]) -> list[dict]:
        """Predice entidades en textos nuevos."""
        if self.modelo is None or self.tokenizer is None:
            self._cargar_modelo()

        from transformers import pipeline
        device_arg = {"device": 0} if torch.cuda.is_available() else {}
        ner_pipeline = pipeline(
            "ner",
            model=self.modelo,
            tokenizer=self.tokenizer,
            aggregation_strategy="simple",
            **device_arg,
        )

        resultados = []
        for texto in textos:
            preds = ner_pipeline(texto)
            entidades = [
                {
                    "start": p["start"],
                    "end": p["end"],
                    "label": p["entity_group"],
                    "score": float(p["score"]),
                    "word": p["word"],
                }
                for p in preds
            ]
            resultados.append({"text": texto, "entities": entidades})

        return resultados

    def _cargar_modelo(self):
        logger.info(f"Cargando modelo desde {self.ruta_modelo}")
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.ruta_modelo))
        self.modelo = AutoModelForTokenClassification.from_pretrained(
            str(self.ruta_modelo)
        )
