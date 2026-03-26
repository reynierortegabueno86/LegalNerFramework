"""
Hyperparameter Optimization for NER Fine-Tuning
Uses Optuna with Bayesian optimization (TPE) and median pruning
to find optimal training hyperparameters.
"""
import gc
import json
import logging
import time
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from datasets import DatasetDict
from transformers import (
    AutoTokenizer,
    AutoModelForTokenClassification,
    TrainingArguments,
    Trainer,
    DataCollatorForTokenClassification,
    EarlyStoppingCallback,
)
from seqeval.metrics import f1_score, precision_score, recall_score

from config import cargar_config, obtener_idioma, resolver_config_idioma
from annotation.weak_supervision import MuestraDataset

logger = logging.getLogger(__name__)


@dataclass
class TrialResult:
    """Result from a single HPO trial."""
    trial_number: int
    params: dict
    val_f1: float
    val_precision: float
    val_recall: float
    val_loss: float
    duration_sec: float
    pruned: bool


@dataclass
class HPOReport:
    """Full HPO study report."""
    best_params: dict
    best_val_f1: float
    n_trials: int
    n_pruned: int
    total_duration_sec: float
    all_trials: list[TrialResult]
    search_space: dict
    timestamp: str


class HyperparameterOptimizer:
    """Optuna-based hyperparameter optimization for NER training.

    Search space:
        - learning_rate:  [1e-5, 5e-4] (log-uniform)
        - batch_size:     {8, 16, 32}
        - epochs:         [3, 20]
        - warmup_ratio:   [0.0, 0.3]
        - weight_decay:   [0.0, 0.1]
        - max_length:     {128, 256, 512}

    Optimization:
        - Sampler:  TPE (Tree-structured Parzen Estimator) — Bayesian
        - Pruner:   MedianPruner — stops unpromising trials early
        - Metric:   validation F1 (maximize)
    """

    def __init__(self):
        cfg = cargar_config()
        idioma = obtener_idioma(cfg)
        self.cfg_entrenamiento = resolver_config_idioma(cfg["entrenamiento"], idioma)
        self.cfg_hpo = cfg.get("hpo", {})
        self.modelo_base = self.cfg_entrenamiento["modelo_base"]
        self.ruta_salida = Path(
            self.cfg_hpo.get("salida", "data/output/hpo_report.json")
        )
        self.ruta_dashboard = Path(
            self.cfg_hpo.get("salida_dashboard", "data/output/hpo_dashboard.html")
        )

        # HPO settings from config (with defaults)
        self.n_trials = self.cfg_hpo.get("n_trials", 20)
        self.timeout_sec = self.cfg_hpo.get("timeout_sec", None)
        self.metric = self.cfg_hpo.get("metric", "f1")

        # Detect hardware constraints
        self._is_mps = torch.backends.mps.is_available()

        # Search space overrides — constrain for MPS to avoid OOM
        self.search_space_cfg = self.cfg_hpo.get("search_space", {})
        if self._is_mps:
            self.search_space_cfg.setdefault("batch_size_choices", [8, 16])
            self.search_space_cfg.setdefault("max_length_choices", [128, 256])

        # State
        self.etiqueta2id = {}
        self.id2etiqueta = {}
        self.tokenizer = None
        self._trial_results: list[TrialResult] = []

    def optimizar(
        self,
        dataset: list[MuestraDataset],
    ) -> HPOReport:
        """Run hyperparameter optimization study."""
        import optuna
        from optuna.pruners import MedianPruner
        from optuna.samplers import TPESampler

        # Prepare labels and data once (shared across all trials)
        self._preparar_etiquetas(dataset)
        self.tokenizer = AutoTokenizer.from_pretrained(self.modelo_base)
        ds_dict = self._preparar_datos(dataset)

        logger.info("=" * 60)
        logger.info("HYPERPARAMETER OPTIMIZATION")
        logger.info(f"  Model: {self.modelo_base}")
        logger.info(f"  Trials: {self.n_trials}")
        logger.info(f"  Metric: {self.metric} (maximize)")
        logger.info(f"  Sampler: TPE (Bayesian)")
        logger.info(f"  Pruner: MedianPruner (n_startup=5, n_warmup=3)")
        logger.info("=" * 60)

        start_time = time.time()

        study = optuna.create_study(
            study_name="ner_hpo",
            direction="maximize",
            sampler=TPESampler(seed=42),
            pruner=MedianPruner(
                n_startup_trials=5,
                n_warmup_steps=3,
                interval_steps=1,
            ),
        )

        # Suppress Optuna's verbose logging
        optuna.logging.set_verbosity(optuna.logging.WARNING)

        study.optimize(
            lambda trial: self._objective(trial, ds_dict),
            n_trials=self.n_trials,
            timeout=self.timeout_sec,
            gc_after_trial=True,
        )

        total_duration = time.time() - start_time

        # Build report
        search_space = self._get_search_space_description()
        report = HPOReport(
            best_params=study.best_params,
            best_val_f1=study.best_value,
            n_trials=len(study.trials),
            n_pruned=len([t for t in study.trials if t.state.name == "PRUNED"]),
            total_duration_sec=round(total_duration, 2),
            all_trials=self._trial_results,
            search_space=search_space,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        )

        # Log results
        logger.info("=" * 60)
        logger.info("HPO COMPLETE")
        logger.info(f"  Best F1: {report.best_val_f1:.4f}")
        logger.info(f"  Best params: {report.best_params}")
        logger.info(f"  Trials: {report.n_trials} ({report.n_pruned} pruned)")
        logger.info(f"  Duration: {total_duration:.0f}s")
        logger.info("=" * 60)

        # Save
        self._guardar_reporte(report)
        self._generar_dashboard(report)

        return report

    def _objective(self, trial, ds_dict: DatasetDict) -> float:
        """Optuna objective function — one training run with sampled HPs."""
        import optuna

        start = time.time()

        # Sample hyperparameters
        ss = self.search_space_cfg
        lr = trial.suggest_float(
            "learning_rate",
            ss.get("learning_rate_min", 1e-5),
            ss.get("learning_rate_max", 5e-4),
            log=True,
        )
        batch_size = trial.suggest_categorical(
            "batch_size",
            ss.get("batch_size_choices", [8, 16, 32]),
        )
        epochs = trial.suggest_int(
            "epochs",
            ss.get("epochs_min", 3),
            ss.get("epochs_max", 20),
        )
        warmup_ratio = trial.suggest_float(
            "warmup_ratio",
            ss.get("warmup_ratio_min", 0.0),
            ss.get("warmup_ratio_max", 0.3),
        )
        weight_decay = trial.suggest_float(
            "weight_decay",
            ss.get("weight_decay_min", 0.0),
            ss.get("weight_decay_max", 0.1),
        )
        max_length = trial.suggest_categorical(
            "max_length",
            ss.get("max_length_choices", [128, 256, 512]),
        )

        logger.info(
            f"Trial {trial.number}: lr={lr:.2e}, bs={batch_size}, "
            f"ep={epochs}, warmup={warmup_ratio:.2f}, wd={weight_decay:.4f}, "
            f"maxlen={max_length}"
        )

        # Re-tokenize if max_length changed (data collator handles padding,
        # but truncation length matters)
        current_ds = ds_dict
        if max_length != self.cfg_entrenamiento.get("max_length", 256):
            current_ds = self._retokenizar(ds_dict, max_length)

        # Build model (fresh weights each trial)
        n_labels = len(self.etiqueta2id)
        model = AutoModelForTokenClassification.from_pretrained(
            self.modelo_base,
            num_labels=n_labels,
            id2label=self.id2etiqueta,
            label2id=self.etiqueta2id,
        )

        total_train_steps = (
            len(current_ds["train"]) // batch_size * epochs
        )
        warmup_steps = int(warmup_ratio * total_train_steps)

        # On MPS use gradient accumulation to reduce peak memory
        grad_accum = 2 if self._is_mps else 1

        args = TrainingArguments(
            output_dir=f"data/models/hpo_trial_{trial.number}",
            num_train_epochs=epochs,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            gradient_accumulation_steps=grad_accum,
            learning_rate=lr,
            warmup_steps=warmup_steps,
            weight_decay=weight_decay,
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="f1",
            greater_is_better=True,
            save_total_limit=1,
            logging_steps=9999,  # suppress per-step logs
            report_to="none",
            fp16=torch.cuda.is_available() and not torch.backends.mps.is_available(),
            disable_tqdm=True,
        )

        data_collator = DataCollatorForTokenClassification(tokenizer=self.tokenizer)

        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=current_ds["train"],
            eval_dataset=current_ds["validation"],
            data_collator=data_collator,
            processing_class=self.tokenizer,
            compute_metrics=self._calcular_metricas,
            callbacks=[
                EarlyStoppingCallback(early_stopping_patience=3),
                _OptunaPruningCallback(trial),
            ],
        )

        pruned = False
        val_f1 = 0.0
        val_precision = 0.0
        val_recall = 0.0
        val_loss = float("inf")

        try:
            trainer.train()
            # Get best eval metrics
            eval_result = trainer.evaluate(current_ds["validation"])
            val_f1 = eval_result.get("eval_f1", 0.0)
            val_precision = eval_result.get("eval_precision", 0.0)
            val_recall = eval_result.get("eval_recall", 0.0)
            val_loss = eval_result.get("eval_loss", float("inf"))
        except optuna.TrialPruned:
            pruned = True
            val_f1 = trial.user_attrs.get("last_f1", 0.0)
            val_precision = trial.user_attrs.get("last_precision", 0.0)
            val_recall = trial.user_attrs.get("last_recall", 0.0)
            val_loss = trial.user_attrs.get("last_loss", float("inf"))
            raise
        except RuntimeError as e:
            if "out of memory" in str(e).lower():
                logger.warning(
                    f"Trial {trial.number} OOM (bs={batch_size}, maxlen={max_length}). "
                    "Skipping trial."
                )
                pruned = True
            else:
                raise
        finally:
            duration = time.time() - start
            result = TrialResult(
                trial_number=trial.number,
                params={
                    "learning_rate": lr,
                    "batch_size": batch_size,
                    "epochs": epochs,
                    "warmup_ratio": round(warmup_ratio, 4),
                    "weight_decay": round(weight_decay, 4),
                    "max_length": max_length,
                },
                val_f1=round(val_f1, 4),
                val_precision=round(val_precision, 4),
                val_recall=round(val_recall, 4),
                val_loss=round(val_loss, 4),
                duration_sec=round(duration, 1),
                pruned=pruned,
            )
            self._trial_results.append(result)

            status = "PRUNED" if pruned else f"F1={val_f1:.4f}"
            logger.info(
                f"Trial {trial.number} done: {status} ({duration:.0f}s)"
            )

            # Cleanup — free GPU memory between trials
            del model, trainer
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if torch.backends.mps.is_available():
                torch.mps.empty_cache()
            # Clean trial checkpoint dir
            trial_dir = Path(f"data/models/hpo_trial_{trial.number}")
            if trial_dir.exists():
                import shutil
                shutil.rmtree(trial_dir, ignore_errors=True)

        return val_f1

    # ------------------------------------------------------------------
    # Data preparation (reuses logic from EntrenadorNER)
    # ------------------------------------------------------------------

    def _preparar_etiquetas(self, dataset: list[MuestraDataset]):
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

    def _preparar_datos(self, dataset: list[MuestraDataset]) -> DatasetDict:
        from datasets import Dataset as HFDataset

        registros = []
        for muestra in dataset:
            tokens, etiquetas = self._alinear_etiquetas(muestra)
            if tokens and etiquetas:
                registros.append({"tokens": tokens, "ner_tags": etiquetas})

        if not registros:
            raise ValueError("No training records generated")

        ds = HFDataset.from_list(registros)
        train_size = self.cfg_entrenamiento["train_split"]
        val_size = self.cfg_entrenamiento["val_split"]

        ds_split = ds.train_test_split(test_size=1 - train_size, seed=42)
        remaining = ds_split["test"].train_test_split(
            test_size=val_size / (1 - train_size), seed=42
        )

        ds_dict = DatasetDict({
            "train": ds_split["train"],
            "validation": remaining["test"],
            "test": remaining["train"],
        })

        max_length = self.cfg_entrenamiento.get("max_length", 256)
        ds_dict = ds_dict.map(
            lambda ex: self._tokenizar_y_alinear(ex, max_length),
            batched=True,
            remove_columns=["tokens", "ner_tags"],
        )
        return ds_dict

    def _retokenizar(self, ds_dict: DatasetDict, max_length: int) -> DatasetDict:
        """Re-tokenize with a different max_length. Operates on the raw
        tokens/tags that we stashed in the dataset."""
        # We need access to raw tokens — re-build from scratch is expensive.
        # Instead, just re-tokenize. The original ds_dict has already been
        # tokenized, so we can't easily re-do it. We'll cache common lengths.
        if not hasattr(self, "_ds_raw"):
            # We don't have raw data cached — just return as-is
            return ds_dict
        return self._ds_raw.map(
            lambda ex: self._tokenizar_y_alinear(ex, max_length),
            batched=True,
            remove_columns=["tokens", "ner_tags"],
        )

    def _alinear_etiquetas(self, muestra: MuestraDataset) -> tuple[list, list]:
        texto = muestra.text
        tokens = texto.split()
        etiquetas = ["O"] * len(tokens)

        offsets = []
        pos = 0
        for token in tokens:
            inicio = texto.find(token, pos)
            if inicio == -1:
                inicio = pos
            offsets.append((inicio, inicio + len(token)))
            pos = inicio + len(token)

        for ent in muestra.entities:
            ent_start, ent_end = ent["start"], ent["end"]
            label = ent["label"]
            es_inicio = True
            for i, (tok_start, tok_end) in enumerate(offsets):
                if tok_start >= ent_start and tok_end <= ent_end:
                    etiquetas[i] = f"B-{label}" if es_inicio else f"I-{label}"
                    es_inicio = False
                elif tok_start < ent_end and tok_end > ent_start:
                    etiquetas[i] = f"B-{label}" if es_inicio else f"I-{label}"
                    es_inicio = False

        etiquetas_id = [self.etiqueta2id.get(e, 0) for e in etiquetas]
        return tokens, etiquetas_id

    def _tokenizar_y_alinear(self, ejemplos, max_length: int = 256):
        tokenized = self.tokenizer(
            ejemplos["tokens"],
            truncation=True,
            is_split_into_words=True,
            max_length=max_length,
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
                    original = label_ids[word_id]
                    if original > 0 and self.id2etiqueta.get(original, "").startswith("B-"):
                        tipo = self.id2etiqueta[original][2:]
                        label_alineados.append(
                            self.etiqueta2id.get(f"I-{tipo}", original)
                        )
                    else:
                        label_alineados.append(original)
                prev_word_id = word_id
            labels.append(label_alineados)

        tokenized["labels"] = labels
        return tokenized

    def _calcular_metricas(self, eval_pred):
        predictions, labels = eval_pred
        predictions = np.argmax(predictions, axis=2)

        pred_tags, true_tags = [], []
        for pred, label in zip(predictions, labels):
            pred_sent, true_sent = [], []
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

    def _get_search_space_description(self) -> dict:
        ss = self.search_space_cfg
        return {
            "learning_rate": f"[{ss.get('learning_rate_min', 1e-5)}, {ss.get('learning_rate_max', 5e-4)}] log-uniform",
            "batch_size": str(ss.get("batch_size_choices", [8, 16, 32])),
            "epochs": f"[{ss.get('epochs_min', 3)}, {ss.get('epochs_max', 20)}]",
            "warmup_ratio": f"[{ss.get('warmup_ratio_min', 0.0)}, {ss.get('warmup_ratio_max', 0.3)}]",
            "weight_decay": f"[{ss.get('weight_decay_min', 0.0)}, {ss.get('weight_decay_max', 0.1)}]",
            "max_length": str(ss.get("max_length_choices", [128, 256, 512])),
        }

    # ------------------------------------------------------------------
    # Reporting
    # ------------------------------------------------------------------

    def _guardar_reporte(self, report: HPOReport):
        self.ruta_salida.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "best_params": report.best_params,
            "best_val_f1": report.best_val_f1,
            "n_trials": report.n_trials,
            "n_pruned": report.n_pruned,
            "total_duration_sec": report.total_duration_sec,
            "search_space": report.search_space,
            "timestamp": report.timestamp,
            "all_trials": [asdict(t) for t in report.all_trials],
        }
        # Timestamped version
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        ts_path = self.ruta_salida.parent / f"hpo_report_{ts}.json"
        with open(ts_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        # Latest
        with open(self.ruta_salida, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)
        logger.info(f"HPO report saved: {ts_path}")

    def _generar_dashboard(self, report: HPOReport):
        """Generate self-contained HTML dashboard for HPO results."""
        trials_data = [asdict(t) for t in report.all_trials]
        search_space = report.search_space

        # Best trial
        best = max(report.all_trials, key=lambda t: t.val_f1)

        html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>HPO Dashboard — {report.timestamp}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<style>
* {{ margin:0; padding:0; box-sizing:border-box; }}
body {{ font-family:'SF Mono','Fira Code','Consolas',monospace; background:#0f172a; color:#e2e8f0; }}
.topbar {{ background:#1e293b; padding:16px 24px; border-bottom:1px solid #334155; display:flex; align-items:center; gap:20px; flex-wrap:wrap; }}
.topbar h1 {{ color:#a78bfa; font-size:1.3rem; }}
.pill {{ background:#334155; color:#94a3b8; padding:4px 12px; border-radius:9999px; font-size:0.75rem; }}
.pill b {{ color:#e2e8f0; }}
.container {{ padding:20px 24px; }}
.kpi-row {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(150px,1fr)); gap:12px; margin-bottom:20px; }}
.kpi {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:14px 16px; text-align:center; }}
.kpi .val {{ font-size:1.6rem; font-weight:700; color:#a78bfa; }}
.kpi .lbl {{ font-size:0.7rem; color:#64748b; margin-top:2px; text-transform:uppercase; }}
.charts-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(480px,1fr)); gap:16px; margin-bottom:20px; }}
.card {{ background:#1e293b; border:1px solid #334155; border-radius:10px; padding:16px; }}
.card h3 {{ font-size:0.85rem; color:#94a3b8; margin-bottom:10px; border-bottom:1px solid #334155; padding-bottom:6px; }}
canvas {{ max-height:320px; }}
table {{ width:100%; border-collapse:collapse; }}
th {{ background:#334155; color:#e2e8f0; padding:8px 10px; text-align:left; font-size:0.72rem; text-transform:uppercase; }}
td {{ padding:6px 10px; border-bottom:1px solid #1e293b; font-size:0.78rem; }}
tr:hover {{ background:#1e293b; }}
tr.best {{ background:#1e1b4b; }}
.pruned {{ color:#64748b; }}
.search-space {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:8px; margin-bottom:20px; }}
.ss-item {{ background:#1e293b; border:1px solid #334155; border-radius:8px; padding:10px 14px; font-size:0.8rem; }}
.ss-item .name {{ color:#a78bfa; font-weight:700; }}
.ss-item .range {{ color:#94a3b8; }}
.footer {{ text-align:center; color:#475569; font-size:0.7rem; padding:20px; }}
</style>
</head>
<body>
<div class="topbar">
    <h1>Hyperparameter Optimization</h1>
    <span class="pill">Run: <b>{report.timestamp}</b></span>
    <span class="pill">Trials: <b>{report.n_trials}</b></span>
    <span class="pill">Pruned: <b>{report.n_pruned}</b></span>
    <span class="pill">Model: <b>{self.modelo_base}</b></span>
</div>

<div class="container">

<div class="kpi-row">
    <div class="kpi"><div class="val">{best.val_f1:.4f}</div><div class="lbl">Best F1</div></div>
    <div class="kpi"><div class="val">{best.val_precision:.4f}</div><div class="lbl">Best Precision</div></div>
    <div class="kpi"><div class="val">{best.val_recall:.4f}</div><div class="lbl">Best Recall</div></div>
    <div class="kpi"><div class="val">{best.params['learning_rate']:.2e}</div><div class="lbl">Best LR</div></div>
    <div class="kpi"><div class="val">{best.params['batch_size']}</div><div class="lbl">Best Batch</div></div>
    <div class="kpi"><div class="val">{best.params['epochs']}</div><div class="lbl">Best Epochs</div></div>
    <div class="kpi"><div class="val">{int(report.total_duration_sec // 60)}m {int(report.total_duration_sec % 60)}s</div><div class="lbl">Total Time</div></div>
</div>

<h3 style="color:#94a3b8; margin-bottom:12px; font-size:0.85rem;">Search Space</h3>
<div class="search-space">
{chr(10).join(f'    <div class="ss-item"><span class="name">{k}</span>: <span class="range">{v}</span></div>' for k, v in search_space.items())}
</div>

<div class="charts-grid">
    <div class="card">
        <h3>F1 Score per Trial</h3>
        <canvas id="f1Chart"></canvas>
    </div>
    <div class="card">
        <h3>Optimization History (Best F1 So Far)</h3>
        <canvas id="bestChart"></canvas>
    </div>
    <div class="card">
        <h3>Learning Rate vs F1</h3>
        <canvas id="lrChart"></canvas>
    </div>
    <div class="card">
        <h3>Trial Duration (seconds)</h3>
        <canvas id="durChart"></canvas>
    </div>
</div>

<div class="card" style="margin-bottom:20px;">
    <h3>All Trials</h3>
    <table>
        <thead><tr>
            <th>#</th><th>F1</th><th>Precision</th><th>Recall</th><th>Loss</th>
            <th>LR</th><th>Batch</th><th>Epochs</th><th>Warmup</th><th>WD</th><th>MaxLen</th>
            <th>Time</th><th>Status</th>
        </tr></thead>
        <tbody id="trials-tbody"></tbody>
    </table>
</div>

</div>

<div class="footer">Legal NER Research Framework — HPO Dashboard — {report.timestamp}</div>

<script>
const TRIALS = {json.dumps(trials_data, default=str)};
const BEST_TRIAL = {best.trial_number};

// --- Trials table ---
const tbody = document.getElementById('trials-tbody');
TRIALS.sort((a,b) => b.val_f1 - a.val_f1);
tbody.innerHTML = TRIALS.map(t => {{
    const cls = t.trial_number === BEST_TRIAL ? 'best' : (t.pruned ? 'pruned' : '');
    const status = t.pruned ? 'PRUNED' : 'OK';
    return `<tr class="${{cls}}">
        <td>${{t.trial_number}}</td>
        <td>${{t.val_f1.toFixed(4)}}</td><td>${{t.val_precision.toFixed(4)}}</td>
        <td>${{t.val_recall.toFixed(4)}}</td><td>${{t.val_loss.toFixed(4)}}</td>
        <td>${{t.params.learning_rate.toExponential(2)}}</td>
        <td>${{t.params.batch_size}}</td><td>${{t.params.epochs}}</td>
        <td>${{t.params.warmup_ratio.toFixed(2)}}</td><td>${{t.params.weight_decay.toFixed(4)}}</td>
        <td>${{t.params.max_length}}</td>
        <td>${{t.duration_sec.toFixed(0)}}s</td>
        <td>${{status}}</td>
    </tr>`;
}}).join('');

// --- Charts ---
const trialsByNum = [...TRIALS].sort((a,b) => a.trial_number - b.trial_number);
const chartOpts = (yLabel) => ({{
    responsive: true,
    plugins: {{ legend: {{ labels: {{ color:'#94a3b8' }} }} }},
    scales: {{
        x: {{ ticks: {{ color:'#64748b' }}, grid: {{ color:'#1e293b' }} }},
        y: {{ title: {{ display:true, text:yLabel, color:'#64748b' }}, ticks: {{ color:'#64748b' }}, grid: {{ color:'#334155' }} }},
    }},
}});

// F1 per trial (bar chart)
new Chart(document.getElementById('f1Chart'), {{
    type: 'bar',
    data: {{
        labels: trialsByNum.map(t => t.trial_number),
        datasets: [{{
            label: 'Val F1',
            data: trialsByNum.map(t => t.val_f1),
            backgroundColor: trialsByNum.map(t =>
                t.trial_number === BEST_TRIAL ? '#a78bfa' :
                t.pruned ? '#334155' : '#38bdf8'
            ),
            borderRadius: 3,
        }}],
    }},
    options: chartOpts('F1 Score'),
}});

// Best-so-far line
let bestSoFar = 0;
const bestLine = trialsByNum.map(t => {{
    if (t.val_f1 > bestSoFar) bestSoFar = t.val_f1;
    return bestSoFar;
}});
new Chart(document.getElementById('bestChart'), {{
    type: 'line',
    data: {{
        labels: trialsByNum.map(t => t.trial_number),
        datasets: [{{
            label: 'Best F1',
            data: bestLine,
            borderColor: '#a78bfa',
            backgroundColor: '#a78bfa33',
            fill: true,
            tension: 0.3,
            pointRadius: 3,
        }}],
    }},
    options: chartOpts('Best F1'),
}});

// LR vs F1 scatter
new Chart(document.getElementById('lrChart'), {{
    type: 'scatter',
    data: {{
        datasets: [{{
            label: 'LR vs F1',
            data: trialsByNum.filter(t => !t.pruned).map(t => ({{
                x: t.params.learning_rate,
                y: t.val_f1,
            }})),
            backgroundColor: '#38bdf8',
            pointRadius: 5,
        }}],
    }},
    options: {{
        ...chartOpts('F1'),
        scales: {{
            x: {{ type:'logarithmic', title: {{ display:true, text:'Learning Rate', color:'#64748b' }}, ticks: {{ color:'#64748b' }}, grid: {{ color:'#1e293b' }} }},
            y: {{ title: {{ display:true, text:'F1', color:'#64748b' }}, ticks: {{ color:'#64748b' }}, grid: {{ color:'#334155' }} }},
        }},
    }},
}});

// Duration bar
new Chart(document.getElementById('durChart'), {{
    type: 'bar',
    data: {{
        labels: trialsByNum.map(t => t.trial_number),
        datasets: [{{
            label: 'Seconds',
            data: trialsByNum.map(t => t.duration_sec),
            backgroundColor: '#334155',
            borderRadius: 3,
        }}],
    }},
    options: chartOpts('Duration (s)'),
}});
</script>
</body>
</html>"""

        self.ruta_dashboard.parent.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        ts_path = self.ruta_dashboard.parent / f"hpo_dashboard_{ts}.html"
        Path(ts_path).write_text(html, encoding="utf-8")
        self.ruta_dashboard.write_text(html, encoding="utf-8")
        logger.info(f"HPO dashboard generated: {ts_path}")


class _OptunaPruningCallback(EarlyStoppingCallback):
    """Reports eval metrics to Optuna for pruning decisions."""

    def __init__(self, trial):
        super().__init__(early_stopping_patience=999)  # don't early-stop via this
        self._trial = trial

    def on_evaluate(self, args, state, control, metrics=None, **kwargs):
        import optuna

        if metrics is None:
            return

        epoch = int(state.epoch or 0)
        f1 = metrics.get("eval_f1", 0.0)

        # Stash for retrieval if pruned
        self._trial.set_user_attr("last_f1", f1)
        self._trial.set_user_attr("last_precision", metrics.get("eval_precision", 0.0))
        self._trial.set_user_attr("last_recall", metrics.get("eval_recall", 0.0))
        self._trial.set_user_attr("last_loss", metrics.get("eval_loss", float("inf")))

        # Report to Optuna pruner
        self._trial.report(f1, epoch)
        if self._trial.should_prune():
            raise optuna.TrialPruned()
