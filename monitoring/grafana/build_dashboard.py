#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""Regenerates dashboards/qwen.json. Edit panels here, then:  uv run monitoring/grafana/build_dashboard.py"""

import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
panels: list[dict] = []
_id = 0


def nid() -> int:
    global _id
    _id += 1
    return _id


def row(title: str, y: int):
    panels.append(
        {
            "type": "row",
            "title": title,
            "id": nid(),
            "collapsed": False,
            "gridPos": {"h": 1, "w": 24, "x": 0, "y": y},
        }
    )


def stat(title, expr, x, y, w=4, h=4, unit="none", decimals=1, thresholds=None, legend=""):
    steps = thresholds or [{"color": "green", "value": None}]
    panels.append(
        {
            "type": "stat",
            "title": title,
            "id": nid(),
            "datasource": DS,
            "gridPos": {"h": h, "w": w, "x": x, "y": y},
            "targets": [{"refId": "A", "expr": expr, "legendFormat": legend, "datasource": DS}],
            "fieldConfig": {
                "defaults": {
                    "unit": unit,
                    "decimals": decimals,
                    "thresholds": {"mode": "absolute", "steps": steps},
                    "color": {"mode": "thresholds"},
                },
                "overrides": [],
            },
            "options": {
                "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                "colorMode": "value",
                "graphMode": "area",
                "textMode": "auto",
                "justifyMode": "auto",
                "orientation": "auto",
            },
        }
    )


def gauge(title, expr, x, y, w=4, h=4, unit="percentunit", max_=1, thresholds=None):
    panels.append(
        {
            "type": "gauge",
            "title": title,
            "id": nid(),
            "datasource": DS,
            "gridPos": {"h": h, "w": w, "x": x, "y": y},
            "targets": [{"refId": "A", "expr": expr, "datasource": DS}],
            "fieldConfig": {
                "defaults": {
                    "unit": unit,
                    "min": 0,
                    "max": max_,
                    "thresholds": {
                        "mode": "absolute",
                        "steps": thresholds
                        or [
                            {"color": "green", "value": None},
                            {"color": "orange", "value": 0.8 * max_},
                            {"color": "red", "value": 0.95 * max_},
                        ],
                    },
                },
                "overrides": [],
            },
            "options": {
                "reduceOptions": {"calcs": ["lastNotNull"], "fields": "", "values": False},
                "showThresholdMarkers": True,
            },
        }
    )


def ts(title, targets, x, y, w=12, h=8, unit="none", stack=False):
    panels.append(
        {
            "type": "timeseries",
            "title": title,
            "id": nid(),
            "datasource": DS,
            "gridPos": {"h": h, "w": w, "x": x, "y": y},
            "targets": [
                {"refId": chr(65 + i), "expr": expr, "legendFormat": legend, "datasource": DS}
                for i, (expr, legend) in enumerate(targets)
            ],
            "fieldConfig": {
                "defaults": {
                    "unit": unit,
                    "custom": {
                        "drawStyle": "line",
                        "lineWidth": 2,
                        "fillOpacity": 12,
                        "showPoints": "never",
                        "spanNulls": True,
                        "stacking": {"mode": "normal" if stack else "none", "group": "A"},
                    },
                },
                "overrides": [],
            },
            "options": {
                "legend": {"displayMode": "list", "placement": "bottom", "showLegend": True},
                "tooltip": {"mode": "multi", "sort": "desc"},
            },
        }
    )


GEN_TPS = "rate(llamacpp:tokens_predicted_total[1m]) / clamp_min(rate(llamacpp:tokens_predicted_seconds_total[1m]), 1e-9)"
PROMPT_TPS = "rate(llamacpp:prompt_tokens_total[1m]) / clamp_min(rate(llamacpp:prompt_seconds_total[1m]), 1e-9)"
ACCEPT = (
    'sum(rate(shim_draft_tokens_total{result="accepted"}[5m])) / '
    'clamp_min(sum(rate(shim_draft_tokens_total{result="drafted"}[5m])), 1e-9)'
)

# --- Row 1: headline
y = 0
row("Inference — llama.cpp + speculative decoding", y)
y += 1
stat(
    "Decode tok/s (server)",
    GEN_TPS,
    0,
    y,
    unit="none",
    thresholds=[
        {"color": "red", "value": None},
        {"color": "orange", "value": 30},
        {"color": "green", "value": 60},
    ],
)
stat(
    "Draft acceptance",
    ACCEPT,
    4,
    y,
    unit="percentunit",
    thresholds=[
        {"color": "red", "value": None},
        {"color": "orange", "value": 0.5},
        {"color": "green", "value": 0.7},
    ],
)
stat(
    "TTFT p50",
    "histogram_quantile(0.5, sum by (le) (rate(shim_ttft_seconds_bucket[5m])))",
    8,
    y,
    unit="s",
    decimals=2,
)
stat("Requests processing", "sum(llamacpp:requests_processing)", 12, y, decimals=0)
stat(
    "Requests queued",
    "sum(llamacpp:requests_deferred)",
    16,
    y,
    decimals=0,
    thresholds=[
        {"color": "green", "value": None},
        {"color": "orange", "value": 1},
        {"color": "red", "value": 4},
    ],
)
stat("Shim in-flight", "sum(shim_inflight_requests)", 20, y, decimals=0)
y += 4

ts("Token throughput", [(GEN_TPS, "decode tok/s"), (PROMPT_TPS, "prefill tok/s")], 0, y)
ts(
    "Per-request decode speed (p50 / p90)",
    [
        (
            "histogram_quantile(0.5, sum by (le) (rate(shim_generation_tokens_per_second_bucket[5m])))",
            "p50",
        ),
        (
            "histogram_quantile(0.9, sum by (le) (rate(shim_generation_tokens_per_second_bucket[5m])))",
            "p90",
        ),
    ],
    12,
    y,
)
y += 8

ts(
    "Speculative drafts",
    [
        ('sum(rate(shim_draft_tokens_total{result="drafted"}[1m]))', "drafted / s"),
        ('sum(rate(shim_draft_tokens_total{result="accepted"}[1m]))', "accepted / s"),
    ],
    0,
    y,
    w=8,
)
ts(
    "Latency",
    [
        ("histogram_quantile(0.5, sum by (le) (rate(shim_ttft_seconds_bucket[5m])))", "TTFT p50"),
        ("histogram_quantile(0.95, sum by (le) (rate(shim_ttft_seconds_bucket[5m])))", "TTFT p95"),
        (
            "histogram_quantile(0.95, sum by (le) (rate(shim_request_duration_seconds_bucket[5m])))",
            "request p95",
        ),
    ],
    8,
    y,
    w=8,
    unit="s",
)
ts(
    "Request rate by endpoint",
    [
        ("sum by (endpoint, status) (rate(shim_requests_total[1m]))", "{{endpoint}} {{status}}"),
    ],
    16,
    y,
    w=8,
    unit="reqps",
)
y += 8

# --- Row 2: GPU
row("RTX 4090", y)
y += 1
gauge("GPU utilization", "max(nvidia_smi_utilization_gpu_ratio)", 0, y)
gauge("VRAM used", "max(nvidia_smi_memory_used_bytes / nvidia_smi_memory_total_bytes)", 4, y)
stat("VRAM used", "max(nvidia_smi_memory_used_bytes)", 8, y, unit="bytes")
stat(
    "Temperature",
    "max(nvidia_smi_temperature_gpu)",
    12,
    y,
    unit="celsius",
    decimals=0,
    thresholds=[
        {"color": "green", "value": None},
        {"color": "orange", "value": 75},
        {"color": "red", "value": 85},
    ],
)
stat(
    "Power draw",
    "max(nvidia_smi_power_draw_watts)",
    16,
    y,
    unit="watt",
    decimals=0,
    thresholds=[
        {"color": "green", "value": None},
        {"color": "orange", "value": 380},
        {"color": "red", "value": 440},
    ],
)
stat("KV cache tokens", "sum(llamacpp:kv_cache_tokens)", 20, y, decimals=0)
y += 4
ts(
    "GPU utilization & memory",
    [
        ("max(nvidia_smi_utilization_gpu_ratio)", "GPU util"),
        ("max(nvidia_smi_utilization_memory_ratio)", "mem bandwidth util"),
        ("max(nvidia_smi_memory_used_bytes / nvidia_smi_memory_total_bytes)", "VRAM used"),
    ],
    0,
    y,
    unit="percentunit",
)
ts(
    "Power, temperature, clocks",
    [
        ("max(nvidia_smi_power_draw_watts)", "power W"),
        ("max(nvidia_smi_temperature_gpu)", "temp °C"),
        ("max(nvidia_smi_clocks_current_sm_clock_hz) / 1e7", "SM clock (×10 MHz)"),
    ],
    12,
    y,
)
y += 8

# --- Row 3: agents
row("LangGraph agent swarm", y)
y += 1
stat("Runs (1h)", 'sum(increase(agent_runs_total{status="ok"}[1h]))', 0, y, decimals=0)
stat(
    "Failed runs (1h)",
    'sum(increase(agent_runs_total{status="error"}[1h]))',
    4,
    y,
    decimals=0,
    thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}],
)
stat(
    "Run p50",
    "histogram_quantile(0.5, sum by (le) (rate(agent_run_duration_seconds_bucket[15m])))",
    8,
    y,
    unit="s",
)
stat("Active workers", "sum(agent_active_workers)", 12, y, decimals=0)
stat("Tool calls (1h)", "sum(increase(agent_tool_calls_total[1h]))", 16, y, decimals=0)
stat(
    "Avg revisions",
    "sum(rate(agent_revisions_sum[1h])) / clamp_min(sum(rate(agent_revisions_count[1h])), 1e-9)",
    20,
    y,
    decimals=2,
)
y += 4
ts(
    "Node latency p50",
    [
        (
            "histogram_quantile(0.5, sum by (le, node) (rate(agent_node_duration_seconds_bucket[5m])))",
            "{{node}}",
        ),
    ],
    0,
    y,
    w=8,
    unit="s",
)
ts(
    "LLM tokens by node",
    [
        ('sum by (node) (rate(agent_llm_tokens_total{type="completion"}[1m]))', "{{node}}"),
    ],
    8,
    y,
    w=8,
    stack=True,
)
ts(
    "Tool calls",
    [
        ("sum by (tool, status) (rate(agent_tool_calls_total[5m]))", "{{tool}} {{status}}"),
    ],
    16,
    y,
    w=8,
    unit="ops",
)
y += 8


# --- Row 4: knowledge retrieval (RAG)
row("Knowledge retrieval (RAG)", y)
y += 1
stat("Chunks indexed", "max(rag_index_points)", 0, y, decimals=0)
stat(
    "Docs indexed (24h)",
    'sum(increase(rag_ingest_documents_total{result="indexed"}[24h]))',
    4,
    y,
    decimals=0,
)
stat(
    "Ingest errors (24h)",
    'sum(increase(rag_ingest_documents_total{result="error"}[24h]))',
    8,
    y,
    decimals=0,
    thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 1}],
)
stat(
    "Oldest source sync",
    "time() - min(rag_last_sync_timestamp_seconds)",
    12,
    y,
    unit="s",
    decimals=0,
    thresholds=[
        {"color": "green", "value": None},
        {"color": "orange", "value": 3600},
        {"color": "red", "value": 21600},
    ],
)
stat(
    "Retrieval p95",
    'histogram_quantile(0.95, sum by (le) (rate(rag_retrieve_seconds_bucket{stage="hybrid"}[15m])))',
    16,
    y,
    unit="s",
    decimals=3,
)
stat(
    "Grounded answers",
    'sum(rate(rag_queries_total{grounded="true"}[1h])) / clamp_min(sum(rate(rag_queries_total[1h])), 1e-9)',
    20,
    y,
    unit="percentunit",
    thresholds=[
        {"color": "red", "value": None},
        {"color": "orange", "value": 0.6},
        {"color": "green", "value": 0.85},
    ],
)
y += 4
ts(
    "Ingestion by source",
    [
        (
            "sum by (source, result) (rate(rag_ingest_documents_total[15m]))",
            "{{source}} {{result}}",
        ),
    ],
    0,
    y,
    w=12,
    unit="ops",
)
ts(
    "Retrieval latency p95 by stage",
    [
        (
            "histogram_quantile(0.95, sum by (le, stage) (rate(rag_retrieve_seconds_bucket[5m])))",
            "{{stage}}",
        ),
    ],
    12,
    y,
    w=12,
    unit="s",
)
y += 8

dashboard = {
    "uid": "qwen",
    "title": "Qwen · RTX 4090 · llama.cpp + Agents",
    "tags": ["llm", "llama.cpp", "qwen", "langgraph"],
    "timezone": "browser",
    "schemaVersion": 39,
    "version": 1,
    "editable": True,
    "refresh": "5s",
    "time": {"from": "now-30m", "to": "now"},
    "timepicker": {"refresh_intervals": ["1s", "5s", "10s", "30s", "1m"]},
    "annotations": {"list": []},
    "templating": {"list": []},
    "panels": panels,
}

out = Path(__file__).parent / "dashboards" / "qwen.json"
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dashboard, indent=2))
print(f"wrote {out} ({len(panels)} panels)")
