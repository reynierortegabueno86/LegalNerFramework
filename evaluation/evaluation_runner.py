"""
Módulo 10b - Ejecutor de Evaluación
Orquesta todas las métricas y genera reportes y dashboard.
"""
import json
import logging
from dataclasses import asdict
from pathlib import Path

from config import cargar_config, obtener_idioma
from evaluation.metrics import (
    calcular_metricas_ner,
    calcular_metricas_span,
    diagnosticar_dataset,
    calcular_calibracion,
)

logger = logging.getLogger(__name__)


class EjecutorEvaluacion:
    def __init__(self):
        cfg = cargar_config()
        self.cfg = cfg["evaluacion"]
        self.ruta_reporte = Path(self.cfg["salida_reporte"])
        self.ruta_dashboard = Path(self.cfg["salida_dashboard"])

    def evaluar_completo(
        self,
        predicciones: list[list[dict]],
        referencias: list[list[dict]],
        dataset: list[dict],
        confianzas: list[float] | None = None,
        correctos: list[bool] | None = None,
    ) -> dict:
        """Ejecuta la suite completa de evaluación."""
        reporte = {}

        # 1. Métricas NER estándar
        logger.info("Calculando métricas NER estándar...")
        metricas_ner = calcular_metricas_ner(predicciones, referencias)
        reporte["metricas_ner"] = asdict(metricas_ner)

        # 2. Métricas de span
        logger.info("Calculando métricas de span...")
        metricas_span = calcular_metricas_span(predicciones, referencias)
        reporte["metricas_span"] = {
            "exacto": asdict(metricas_span.exacto),
            "parcial": asdict(metricas_span.parcial),
        }

        # 3. Diagnóstico del dataset
        logger.info("Analizando distribución del dataset...")
        diagnostico = diagnosticar_dataset(dataset)
        reporte["diagnostico_dataset"] = asdict(diagnostico)

        # 4. Calibración
        if confianzas and correctos:
            logger.info("Calculando calibración...")
            calibracion = calcular_calibracion(confianzas, correctos)
            reporte["calibracion"] = calibracion

        # 5. BERTScore (si habilitado)
        if self.cfg.get("usar_bertscore"):
            try:
                logger.info("Calculando BERTScore...")
                bertscore = self._calcular_bertscore(predicciones, referencias)
                reporte["bertscore"] = bertscore
            except Exception as e:
                logger.warning(f"BERTScore no disponible: {e}")

        # Guardar
        self._guardar_reporte(reporte)
        self._generar_dashboard(reporte)

        logger.info(
            f"Evaluación completa - F1: {metricas_ner.f1:.4f}, "
            f"Precision: {metricas_ner.precision:.4f}, "
            f"Recall: {metricas_ner.recall:.4f}"
        )
        return reporte

    def _calcular_bertscore(
        self, predicciones: list[list[dict]], referencias: list[list[dict]]
    ) -> dict:
        from bert_score import score as bert_score

        # Extraer textos de entidades
        pred_textos = []
        ref_textos = []
        for preds, refs in zip(predicciones, referencias):
            for p in preds:
                pred_textos.append(p.get("word", p.get("text", "")))
            for r in refs:
                ref_textos.append(r.get("word", r.get("text", "")))

        # Alinear longitudes
        min_len = min(len(pred_textos), len(ref_textos))
        if min_len == 0:
            return {"precision": 0, "recall": 0, "f1": 0}

        cfg = cargar_config()
        idioma = obtener_idioma(cfg)
        P, R, F1 = bert_score(
            pred_textos[:min_len],
            ref_textos[:min_len],
            model_type=self.cfg["modelo_bertscore"],
            lang=idioma,
        )

        return {
            "precision": float(P.mean()),
            "recall": float(R.mean()),
            "f1": float(F1.mean()),
        }

    def _guardar_reporte(self, reporte: dict):
        self.ruta_reporte.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ruta_reporte, "w", encoding="utf-8") as f:
            json.dump(reporte, f, ensure_ascii=False, indent=2, default=str)
        logger.info(f"Reporte guardado en {self.ruta_reporte}")

    def _generar_dashboard(self, reporte: dict):
        """Genera un dashboard HTML con los resultados de evaluación."""
        metricas = reporte.get("metricas_ner", {})
        por_tipo = metricas.get("por_tipo", {})
        diagnostico = reporte.get("diagnostico_dataset", {})
        distribucion = diagnostico.get("distribucion_entidades", {})

        # Generar filas de la tabla por tipo
        filas_tipo = ""
        for tipo, m in sorted(por_tipo.items()):
            filas_tipo += f"""
            <tr>
                <td>{tipo}</td>
                <td>{m.get('precision', 0):.4f}</td>
                <td>{m.get('recall', 0):.4f}</td>
                <td>{m.get('f1', 0):.4f}</td>
                <td>{m.get('soporte', 0)}</td>
            </tr>"""

        # Datos para gráfico de distribución
        labels_dist = list(distribucion.keys())
        valores_dist = list(distribucion.values())

        # Calibración
        cal = reporte.get("calibracion", {})
        cal_bins = cal.get("bins", [])
        ece = cal.get("ece", "N/A")

        idioma = obtener_idioma(cargar_config())
        dashboard_subtitle = (
            "NER system for EU legal documents in English"
            if idioma == "en"
            else "Sistema de NER para documentos legales de la UE en español"
        )

        html = f"""<!DOCTYPE html>
<html lang="{idioma}">
<head>
    <meta charset="UTF-8">
    <title>NER Evaluation Dashboard - Legal EU</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body {{ font-family: 'Segoe UI', system-ui, sans-serif; background: #0f172a; color: #e2e8f0; padding: 24px; }}
        h1 {{ color: #38bdf8; margin-bottom: 8px; font-size: 1.8rem; }}
        h2 {{ color: #94a3b8; margin: 24px 0 12px; font-size: 1.2rem; border-bottom: 1px solid #334155; padding-bottom: 8px; }}
        .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 16px; margin: 16px 0; }}
        .card {{ background: #1e293b; border-radius: 12px; padding: 20px; border: 1px solid #334155; }}
        .card .valor {{ font-size: 2.2rem; font-weight: 700; color: #38bdf8; }}
        .card .titulo {{ font-size: 0.85rem; color: #94a3b8; margin-top: 4px; }}
        table {{ width: 100%; border-collapse: collapse; margin: 12px 0; }}
        th {{ background: #334155; color: #e2e8f0; padding: 10px 12px; text-align: left; font-size: 0.85rem; }}
        td {{ padding: 8px 12px; border-bottom: 1px solid #1e293b; font-size: 0.85rem; }}
        tr:hover {{ background: #1e293b; }}
        .chart-container {{ background: #1e293b; border-radius: 12px; padding: 20px; border: 1px solid #334155; margin: 16px 0; }}
        canvas {{ max-height: 350px; }}
    </style>
</head>
<body>
    <h1>Dashboard de Evaluación NER</h1>
    <p style="color:#64748b;">{dashboard_subtitle}</p>

    <h2>Métricas Globales</h2>
    <div class="grid">
        <div class="card">
            <div class="valor">{metricas.get('precision', 0):.4f}</div>
            <div class="titulo">Precision</div>
        </div>
        <div class="card">
            <div class="valor">{metricas.get('recall', 0):.4f}</div>
            <div class="titulo">Recall</div>
        </div>
        <div class="card">
            <div class="valor">{metricas.get('f1', 0):.4f}</div>
            <div class="titulo">F1-Score</div>
        </div>
        <div class="card">
            <div class="valor">{diagnostico.get('total_entidades', 0)}</div>
            <div class="titulo">Total Entidades</div>
        </div>
        <div class="card">
            <div class="valor">{diagnostico.get('tipos_unicos', 0)}</div>
            <div class="titulo">Tipos Únicos</div>
        </div>
        <div class="card">
            <div class="valor">{diagnostico.get('indice_desbalance', 0):.3f}</div>
            <div class="titulo">Índice Desbalance (Gini)</div>
        </div>
    </div>

    <h2>Métricas por Tipo de Entidad</h2>
    <table>
        <thead>
            <tr><th>Tipo</th><th>Precision</th><th>Recall</th><th>F1</th><th>Soporte</th></tr>
        </thead>
        <tbody>{filas_tipo}</tbody>
    </table>

    <h2>Distribución de Entidades</h2>
    <div class="chart-container">
        <canvas id="distChart"></canvas>
    </div>

    <h2>Calibración (ECE: {ece})</h2>
    <div class="chart-container">
        <canvas id="calChart"></canvas>
    </div>

    <script>
        const distCtx = document.getElementById('distChart').getContext('2d');
        new Chart(distCtx, {{
            type: 'bar',
            data: {{
                labels: {json.dumps(labels_dist)},
                datasets: [{{
                    label: 'Frecuencia',
                    data: {json.dumps(valores_dist)},
                    backgroundColor: '#38bdf8',
                    borderRadius: 4,
                }}]
            }},
            options: {{
                responsive: true,
                plugins: {{ legend: {{ display: false }} }},
                scales: {{
                    x: {{ ticks: {{ color: '#94a3b8', maxRotation: 45 }} }},
                    y: {{ ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#334155' }} }}
                }}
            }}
        }});

        const calData = {json.dumps(cal_bins)};
        const calCtx = document.getElementById('calChart').getContext('2d');
        new Chart(calCtx, {{
            type: 'bar',
            data: {{
                labels: calData.map(b => b.bin),
                datasets: [
                    {{
                        label: 'Confianza Media',
                        data: calData.map(b => b.confianza_media),
                        backgroundColor: '#38bdf8',
                        borderRadius: 4,
                    }},
                    {{
                        label: 'Precisión Real',
                        data: calData.map(b => b.precision_media),
                        backgroundColor: '#f472b6',
                        borderRadius: 4,
                    }}
                ]
            }},
            options: {{
                responsive: true,
                plugins: {{ legend: {{ labels: {{ color: '#e2e8f0' }} }} }},
                scales: {{
                    x: {{ ticks: {{ color: '#94a3b8' }} }},
                    y: {{ ticks: {{ color: '#94a3b8' }}, grid: {{ color: '#334155' }}, max: 1 }}
                }}
            }}
        }});
    </script>
</body>
</html>"""

        self.ruta_dashboard.parent.mkdir(parents=True, exist_ok=True)
        with open(self.ruta_dashboard, "w", encoding="utf-8") as f:
            f.write(html)
        logger.info(f"Dashboard generado en {self.ruta_dashboard}")
