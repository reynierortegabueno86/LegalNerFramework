"""
Training Monitor — TensorBoard-style HTML dashboard for NER training.
Captures per-step and per-epoch metrics via a HuggingFace TrainerCallback,
then generates a self-contained interactive HTML dashboard.
"""
import json
import logging
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

from transformers import TrainerCallback

logger = logging.getLogger(__name__)


@dataclass
class TrainingSnapshot:
    """A single metric recording."""
    step: int
    epoch: float
    timestamp: float
    metric: str
    value: float
    phase: str  # "train" | "eval"


class TrainingMonitorCallback(TrainerCallback):
    """HuggingFace TrainerCallback that records all metrics for the dashboard."""

    def __init__(self):
        self.snapshots: list[TrainingSnapshot] = []
        self._start_time: float = 0.0
        self._epoch_start: float = 0.0
        self.epoch_durations: list[dict] = []
        self.run_metadata: dict = {}

    def on_train_begin(self, args, state, control, **kwargs):
        self._start_time = time.time()
        self.run_metadata = {
            "start_time": self._start_time,
            "num_epochs": args.num_train_epochs,
            "batch_size": args.per_device_train_batch_size,
            "learning_rate": args.learning_rate,
            "warmup_steps": args.warmup_steps,
            "weight_decay": args.weight_decay,
            "total_steps": state.max_steps,
            "model": getattr(args, "output_dir", ""),
        }

    def on_epoch_begin(self, args, state, control, **kwargs):
        self._epoch_start = time.time()

    def on_epoch_end(self, args, state, control, **kwargs):
        duration = time.time() - self._epoch_start
        self.epoch_durations.append({
            "epoch": state.epoch,
            "duration_sec": round(duration, 2),
        })

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        step = state.global_step
        epoch = state.epoch or 0.0
        ts = time.time() - self._start_time

        for key, value in logs.items():
            if not isinstance(value, (int, float)):
                continue
            if key.startswith("eval_"):
                metric_name = key[5:]  # strip "eval_"
                phase = "eval"
            else:
                metric_name = key
                phase = "train"
            self.snapshots.append(TrainingSnapshot(
                step=step,
                epoch=round(epoch, 4),
                timestamp=round(ts, 3),
                metric=metric_name,
                value=round(float(value), 6),
                phase=phase,
            ))

    def on_train_end(self, args, state, control, **kwargs):
        self.run_metadata["end_time"] = time.time()
        self.run_metadata["total_duration_sec"] = round(
            time.time() - self._start_time, 2
        )
        self.run_metadata["final_step"] = state.global_step

    def get_data(self) -> dict:
        """Return all collected data as a serializable dict."""
        return {
            "metadata": self.run_metadata,
            "snapshots": [asdict(s) for s in self.snapshots],
            "epoch_durations": self.epoch_durations,
        }


def generate_training_dashboard(monitor_data: dict, output_path: str | Path) -> Path:
    """Generate a self-contained HTML dashboard from monitor data."""
    from datetime import datetime

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    meta = monitor_data["metadata"]
    snapshots = monitor_data["snapshots"]
    epoch_durations = monitor_data["epoch_durations"]

    # Run timestamp for versioning
    start_ts = meta.get("start_time", 0)
    if start_ts:
        run_timestamp = datetime.fromtimestamp(start_ts).strftime("%Y-%m-%d %H:%M:%S")
    else:
        run_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    run_id = datetime.fromtimestamp(start_ts).strftime("%Y%m%d_%H%M%S") if start_ts else "unknown"

    # Organize data by (phase, metric)
    series: dict[str, list] = {}
    for s in snapshots:
        key = f"{s['phase']}/{s['metric']}"
        series.setdefault(key, []).append(s)

    total_dur = meta.get("total_duration_sec", 0)
    minutes = int(total_dur // 60)
    seconds = int(total_dur % 60)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>NER Training Monitor — {run_id}</title>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4"></script>
<script src="https://cdn.jsdelivr.net/npm/chartjs-plugin-zoom@2"></script>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ font-family: 'SF Mono', 'Fira Code', 'Consolas', monospace; background: #0f172a; color: #e2e8f0; }}
.topbar {{
    background: #1e293b; padding: 16px 24px; border-bottom: 1px solid #334155;
    display: flex; align-items: center; gap: 24px; flex-wrap: wrap;
}}
.topbar h1 {{ color: #38bdf8; font-size: 1.3rem; white-space: nowrap; }}
.topbar .pill {{
    background: #334155; color: #94a3b8; padding: 4px 12px;
    border-radius: 9999px; font-size: 0.75rem;
}}
.topbar .pill b {{ color: #e2e8f0; }}
.container {{ padding: 20px 24px; }}
.kpi-row {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
    gap: 12px; margin-bottom: 20px;
}}
.kpi {{
    background: #1e293b; border: 1px solid #334155; border-radius: 10px;
    padding: 14px 16px; text-align: center;
}}
.kpi .val {{ font-size: 1.6rem; font-weight: 700; color: #38bdf8; }}
.kpi .lbl {{ font-size: 0.7rem; color: #64748b; margin-top: 2px; text-transform: uppercase; letter-spacing: 0.05em; }}
.charts-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(480px, 1fr));
    gap: 16px;
}}
.chart-card {{
    background: #1e293b; border: 1px solid #334155; border-radius: 10px;
    padding: 16px;
}}
.chart-card h3 {{
    font-size: 0.85rem; color: #94a3b8; margin-bottom: 10px;
    border-bottom: 1px solid #334155; padding-bottom: 6px;
}}
canvas {{ max-height: 300px; }}
.tab-bar {{
    display: flex; gap: 4px; margin-bottom: 16px; flex-wrap: wrap;
}}
.tab-btn {{
    background: #334155; color: #94a3b8; border: none; padding: 6px 14px;
    border-radius: 6px; cursor: pointer; font-size: 0.75rem; font-family: inherit;
}}
.tab-btn.active {{ background: #38bdf8; color: #0f172a; font-weight: 700; }}
.epoch-table {{ width: 100%; border-collapse: collapse; margin-top: 12px; }}
.epoch-table th {{
    background: #334155; color: #e2e8f0; padding: 8px 12px; text-align: left;
    font-size: 0.75rem; text-transform: uppercase;
}}
.epoch-table td {{ padding: 6px 12px; border-bottom: 1px solid #1e293b; font-size: 0.8rem; }}
.epoch-table tr:hover {{ background: #1e293b; }}
.footer {{
    text-align: center; color: #475569; font-size: 0.7rem;
    padding: 20px; margin-top: 24px;
}}
</style>
</head>
<body>
<div class="topbar">
    <h1>NER Training Monitor</h1>
    <span class="pill">Run: <b>{run_timestamp}</b></span>
    <span class="pill">ID: <b>{run_id}</b></span>
    <span class="pill">Epochs: <b>{meta.get('num_epochs', '?')}</b></span>
    <span class="pill">Batch: <b>{meta.get('batch_size', '?')}</b></span>
    <span class="pill">LR: <b>{meta.get('learning_rate', '?')}</b></span>
    <span class="pill">Steps: <b>{meta.get('final_step', meta.get('total_steps', '?'))}</b></span>
    <span class="pill">Duration: <b>{minutes}m {seconds}s</b></span>
</div>

<div class="container">

<!-- KPI cards -->
<div class="kpi-row" id="kpi-row"></div>

<!-- Tab bar for chart views -->
<div class="tab-bar" id="tab-bar"></div>

<!-- Chart grid -->
<div class="charts-grid" id="charts-grid"></div>

<!-- Epoch timing table -->
<div class="chart-card" style="margin-top: 16px;">
    <h3>Epoch Timing</h3>
    <table class="epoch-table">
        <thead><tr><th>Epoch</th><th>Duration</th><th>Cumulative</th></tr></thead>
        <tbody id="epoch-tbody"></tbody>
    </table>
</div>

</div><!-- container -->

<div class="footer">Generated by Legal NER Research Framework &mdash; Training Monitor &mdash; Run {run_timestamp} ({run_id})</div>

<script>
// --- DATA ---
const SERIES = {json.dumps({k: v for k, v in series.items()}, default=str)};
const EPOCH_DURATIONS = {json.dumps(epoch_durations)};

// --- COLORS ---
const PALETTE = {{
    'train': '#38bdf8',
    'eval': '#f472b6',
}};
const METRIC_COLORS = [
    '#38bdf8','#f472b6','#a78bfa','#34d399','#fbbf24','#fb923c','#f87171','#22d3ee',
];

// --- HELPERS ---
function fmt(v) {{
    if (v === null || v === undefined) return '—';
    if (Math.abs(v) < 0.001 && v !== 0) return v.toExponential(3);
    if (Math.abs(v) >= 1000) return v.toFixed(1);
    return v.toFixed(4);
}}

// --- KPI CARDS ---
function renderKPIs() {{
    const kpiRow = document.getElementById('kpi-row');
    // Find last eval metrics
    const evalKeys = Object.keys(SERIES).filter(k => k.startsWith('eval/'));
    const trainLoss = SERIES['train/loss'];
    const kpis = [];

    if (trainLoss && trainLoss.length) {{
        const last = trainLoss[trainLoss.length - 1];
        kpis.push({{val: fmt(last.value), lbl: 'Final Train Loss'}});
    }}
    for (const key of evalKeys) {{
        const pts = SERIES[key];
        if (pts && pts.length) {{
            const last = pts[pts.length - 1];
            kpis.push({{val: fmt(last.value), lbl: key.replace('eval/', 'Val ')}});
        }}
    }}
    kpis.push({{val: '{minutes}m {seconds}s', lbl: 'Total Time'}});
    kpis.push({{val: '{meta.get("final_step", "?")}', lbl: 'Total Steps'}});

    kpiRow.innerHTML = kpis.map(k =>
        `<div class="kpi"><div class="val">${{k.val}}</div><div class="lbl">${{k.lbl}}</div></div>`
    ).join('');
}}

// --- CHART RENDERING ---
const charts = {{}};
const chartConfigs = {{}};

function makeChart(canvasId, config) {{
    const ctx = document.getElementById(canvasId).getContext('2d');
    const c = new Chart(ctx, config);
    charts[canvasId] = c;
    return c;
}}

function buildChartConfig(title, datasets, xKey) {{
    return {{
        type: 'line',
        data: {{ datasets }},
        options: {{
            responsive: true,
            maintainAspectRatio: true,
            interaction: {{ mode: 'index', intersect: false }},
            plugins: {{
                legend: {{ labels: {{ color: '#94a3b8', font: {{ size: 11 }} }} }},
                title: {{ display: false }},
                zoom: {{
                    pan: {{ enabled: true, mode: 'x' }},
                    zoom: {{ wheel: {{ enabled: true }}, pinch: {{ enabled: true }}, mode: 'x' }},
                }},
            }},
            scales: {{
                x: {{
                    type: 'linear',
                    title: {{ display: true, text: xKey === 'step' ? 'Step' : 'Epoch', color: '#64748b' }},
                    ticks: {{ color: '#64748b' }},
                    grid: {{ color: '#1e293b' }},
                }},
                y: {{
                    ticks: {{ color: '#64748b' }},
                    grid: {{ color: '#334155' }},
                }},
            }},
        }},
    }};
}}

// Group series by metric name (across phases)
function groupByMetric() {{
    const groups = {{}};
    for (const [key, pts] of Object.entries(SERIES)) {{
        const [phase, ...rest] = key.split('/');
        const metric = rest.join('/');
        if (!groups[metric]) groups[metric] = {{}};
        groups[metric][phase] = pts;
    }}
    return groups;
}}

function renderCharts(xKey) {{
    const grid = document.getElementById('charts-grid');
    // Destroy existing charts
    Object.values(charts).forEach(c => c.destroy());
    Object.keys(charts).forEach(k => delete charts[k]);
    grid.innerHTML = '';

    const groups = groupByMetric();
    let colorIdx = 0;

    for (const [metric, phases] of Object.entries(groups)) {{
        const cardDiv = document.createElement('div');
        cardDiv.className = 'chart-card';
        const title = metric.charAt(0).toUpperCase() + metric.slice(1);
        cardDiv.innerHTML = `<h3>${{title}}</h3><canvas id="chart-${{metric}}"></canvas>`;
        grid.appendChild(cardDiv);

        const datasets = [];
        for (const [phase, pts] of Object.entries(phases)) {{
            const color = PALETTE[phase] || METRIC_COLORS[colorIdx % METRIC_COLORS.length];
            datasets.push({{
                label: `${{phase}}/${{metric}}`,
                data: pts.map(p => ({{ x: xKey === 'step' ? p.step : p.epoch, y: p.value }})),
                borderColor: color,
                backgroundColor: color + '33',
                borderWidth: 1.5,
                pointRadius: 2,
                tension: 0.3,
                fill: metric === 'loss',
            }});
            colorIdx++;
        }}

        const config = buildChartConfig(title, datasets, xKey);
        makeChart(`chart-${{metric}}`, config);
    }}
}}

// --- TABS ---
let activeTab = 'step';
function renderTabs() {{
    const bar = document.getElementById('tab-bar');
    bar.innerHTML = `
        <button class="tab-btn ${{activeTab==='step'?'active':''}}" onclick="switchTab('step')">By Step</button>
        <button class="tab-btn ${{activeTab==='epoch'?'active':''}}" onclick="switchTab('epoch')">By Epoch</button>
    `;
}}

function switchTab(tab) {{
    activeTab = tab;
    renderTabs();
    renderCharts(tab);
}}

// --- EPOCH TABLE ---
function renderEpochTable() {{
    const tbody = document.getElementById('epoch-tbody');
    let cum = 0;
    tbody.innerHTML = EPOCH_DURATIONS.map(e => {{
        cum += e.duration_sec;
        const m = Math.floor(e.duration_sec / 60);
        const s = Math.round(e.duration_sec % 60);
        const cm = Math.floor(cum / 60);
        const cs = Math.round(cum % 60);
        return `<tr><td>${{e.epoch}}</td><td>${{m}}m ${{s}}s</td><td>${{cm}}m ${{cs}}s</td></tr>`;
    }}).join('');
}}

// --- INIT ---
renderKPIs();
renderTabs();
renderCharts('step');
renderEpochTable();
</script>
</body>
</html>"""

    output_path.write_text(html, encoding="utf-8")
    logger.info(f"Training dashboard generated: {output_path}")
    return output_path
