"""
Módulo 10a - Métricas de Evaluación
Implementa métricas estándar y avanzadas para NER.
"""
import logging
from collections import Counter, defaultdict
from dataclasses import dataclass, field

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class MetricasNER:
    precision: float = 0.0
    recall: float = 0.0
    f1: float = 0.0
    por_tipo: dict = field(default_factory=dict)


@dataclass
class MetricasSpan:
    exacto: MetricasNER = field(default_factory=MetricasNER)
    parcial: MetricasNER = field(default_factory=MetricasNER)


@dataclass
class DiagnosticoDataset:
    distribucion_entidades: dict = field(default_factory=dict)
    entidades_long_tail: list = field(default_factory=list)
    indice_desbalance: float = 0.0
    total_entidades: int = 0
    tipos_unicos: int = 0


def calcular_metricas_ner(
    predicciones: list[list[dict]], referencias: list[list[dict]]
) -> MetricasNER:
    """Calcula precision, recall, F1 estándar para NER."""
    tp = defaultdict(int)
    fp = defaultdict(int)
    fn = defaultdict(int)

    for preds, refs in zip(predicciones, referencias):
        preds_set = {(e["start"], e["end"], e["label"]) for e in preds}
        refs_set = {(e["start"], e["end"], e["label"]) for e in refs}

        for p in preds_set:
            if p in refs_set:
                tp[p[2]] += 1
            else:
                fp[p[2]] += 1

        for r in refs_set:
            if r not in preds_set:
                fn[r[2]] += 1

    todos_tipos = set(tp.keys()) | set(fp.keys()) | set(fn.keys())
    por_tipo = {}
    total_tp = total_fp = total_fn = 0

    for tipo in sorted(todos_tipos):
        t, f_p, f_n = tp[tipo], fp[tipo], fn[tipo]
        total_tp += t
        total_fp += f_p
        total_fn += f_n

        prec = t / (t + f_p) if (t + f_p) > 0 else 0
        rec = t / (t + f_n) if (t + f_n) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0

        por_tipo[tipo] = {"precision": prec, "recall": rec, "f1": f1, "soporte": t + f_n}

    prec_global = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    rec_global = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1_global = (
        2 * prec_global * rec_global / (prec_global + rec_global)
        if (prec_global + rec_global) > 0
        else 0
    )

    return MetricasNER(
        precision=prec_global,
        recall=rec_global,
        f1=f1_global,
        por_tipo=por_tipo,
    )


def calcular_metricas_span(
    predicciones: list[list[dict]], referencias: list[list[dict]]
) -> MetricasSpan:
    """Calcula métricas a nivel de span (exacto y parcial)."""
    exacto = calcular_metricas_ner(predicciones, referencias)

    # Parcial: cuenta como match si hay solapamiento y mismo tipo
    tp_parcial = defaultdict(int)
    fp_parcial = defaultdict(int)
    fn_parcial = defaultdict(int)

    for preds, refs in zip(predicciones, referencias):
        matched_refs = set()
        for p in preds:
            encontrado = False
            for j, r in enumerate(refs):
                if j in matched_refs:
                    continue
                if p["label"] == r["label"] and _hay_solapamiento(p, r):
                    tp_parcial[p["label"]] += 1
                    matched_refs.add(j)
                    encontrado = True
                    break
            if not encontrado:
                fp_parcial[p["label"]] += 1

        for j, r in enumerate(refs):
            if j not in matched_refs:
                fn_parcial[r["label"]] += 1

    todos_tipos = set(tp_parcial.keys()) | set(fp_parcial.keys()) | set(fn_parcial.keys())
    por_tipo = {}
    total_tp = total_fp = total_fn = 0

    for tipo in sorted(todos_tipos):
        t, f_p, f_n = tp_parcial[tipo], fp_parcial[tipo], fn_parcial[tipo]
        total_tp += t
        total_fp += f_p
        total_fn += f_n
        prec = t / (t + f_p) if (t + f_p) > 0 else 0
        rec = t / (t + f_n) if (t + f_n) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        por_tipo[tipo] = {"precision": prec, "recall": rec, "f1": f1}

    prec_g = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0
    rec_g = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0
    f1_g = 2 * prec_g * rec_g / (prec_g + rec_g) if (prec_g + rec_g) > 0 else 0

    parcial = MetricasNER(precision=prec_g, recall=rec_g, f1=f1_g, por_tipo=por_tipo)
    return MetricasSpan(exacto=exacto, parcial=parcial)


def _hay_solapamiento(a: dict, b: dict) -> bool:
    return a["start"] < b["end"] and b["start"] < a["end"]


def diagnosticar_dataset(dataset: list[dict]) -> DiagnosticoDataset:
    """Analiza distribución y balance del dataset."""
    contador = Counter()
    for muestra in dataset:
        for ent in muestra.get("entities", []):
            contador[ent["label"]] += 1

    total = sum(contador.values())
    n_tipos = len(contador)

    # Índice de desbalance (Gini)
    if n_tipos > 0 and total > 0:
        frecuencias = sorted(contador.values())
        n = len(frecuencias)
        indice = sum(
            (2 * i - n + 1) * f for i, f in enumerate(frecuencias)
        ) / (n * total)
    else:
        indice = 0.0

    # Long-tail: tipos con menos del 1% de las entidades
    umbral_long_tail = max(1, total * 0.01)
    long_tail = [
        {"tipo": tipo, "frecuencia": freq}
        for tipo, freq in contador.most_common()
        if freq < umbral_long_tail
    ]

    return DiagnosticoDataset(
        distribucion_entidades=dict(contador.most_common()),
        entidades_long_tail=long_tail,
        indice_desbalance=indice,
        total_entidades=total,
        tipos_unicos=n_tipos,
    )


def calcular_calibracion(
    confianzas: list[float], correctos: list[bool], n_bins: int = 10
) -> dict:
    """Calcula curva de calibración de confianza."""
    bins = np.linspace(0, 1, n_bins + 1)
    resultados = []

    for i in range(n_bins):
        low, high = bins[i], bins[i + 1]
        mask = [(low <= c < high) for c in confianzas]
        n = sum(mask)
        if n > 0:
            conf_promedio = np.mean([c for c, m in zip(confianzas, mask) if m])
            acc_promedio = np.mean([int(c) for c, m in zip(correctos, mask) if m])
            resultados.append({
                "bin": f"{low:.1f}-{high:.1f}",
                "confianza_media": float(conf_promedio),
                "precision_media": float(acc_promedio),
                "n_muestras": n,
            })

    # ECE (Expected Calibration Error)
    total = len(confianzas)
    ece = sum(
        r["n_muestras"] / total * abs(r["confianza_media"] - r["precision_media"])
        for r in resultados
    ) if total > 0 else 0

    return {"bins": resultados, "ece": float(ece)}
