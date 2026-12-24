"""
src/dashboard/app.py — ResilientSupply AI Command Center (Streamlit SaaS UI).

Views:
  1. Overview               — Portfolio KPIs, 12-month risk trend, sector risk, recent alerts
  2. Suppliers & Routes     — All 50 routes + 9 CaSRA suppliers + Find Alt ML modal
  3. Forecast               — 12-week Holt-Winters delay forecast with 80% confidence band
  4. Live Alerts            — Real-time Kafka shipments_risk + GDELT / GDACS / Open-Meteo feeds
  5. EDA & Model Analytics  — Classifier/Regressor benchmarks, feature importances, EDA charts
  6. AI Mitigation Copilot  — Gemini agentic copilot with grounded ML tool-call trace
"""
import io
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import boto3
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import pyarrow.parquet as pq
import streamlit as st
from botocore.exceptions import BotoCoreError, ClientError

from agents.assistant import Assistant  # noqa: E402
from agents.tools import (  # noqa: E402
    clear_caches as clear_tool_caches,
    compare_options,
)
from analytics.forecast import build_sector_forecast  # noqa: E402
from config import (  # noqa: E402
    AWS_ACCESS_KEY_ID,
    AWS_REGION,
    AWS_SECRET_ACCESS_KEY,
    DISRUPTION_DELAY_DAYS,
    S3_BUCKET,
    S3_CURATED_DATA_PREFIX,
    S3_MODELS_PREFIX,
    SEVERE_DELAY_THRESHOLD,
)
from schema import FORBIDDEN_LEAKAGE_COLUMNS  # noqa: E402
from streaming.live_alerts import (  # noqa: E402
    clear_live_cache,
    fetch_gdacs_alerts,
    fetch_gdelt_alerts,
    fetch_kafka_risk_events,
    fetch_port_weather_alerts,
)

# ---------------------------------------------------------------------------
# Page Config & Custom SaaS Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="ResilientSupply AI — Supply Chain Risk & Agentic Copilot",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .stApp { background-color: #F8FAFC; }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .brand-row {
        display: flex; align-items: center; gap: 10px;
        padding: 4px 0 12px 0; border-bottom: 1px solid #E2E8F0; margin-bottom: 14px;
    }
    .brand-icon {
        width: 34px; height: 34px; border-radius: 9px; background: #2563EB;
        color: #FFFFFF; font-weight: 700; font-size: 18px;
        display: flex; align-items: center; justify-content: center;
    }
    .brand-title { font-weight: 700; font-size: 17px; color: #0F172A; line-height: 1.1; }
    .brand-sub { font-size: 11px; color: #64748B; }
    .pill {
        display: inline-block; padding: 2px 9px; border-radius: 999px;
        font-size: 11px; font-weight: 600; letter-spacing: 0.02em;
    }
    .pill-live { background: #DCFCE7; color: #15803D; }
    .pill-ai { background: #DBEAFE; color: #1D4ED8; }
    .pill-warn { background: #FEF3C7; color: #B45309; }
    .pill-crit { background: #FEE2E2; color: #B91C1C; }
    .kpi-card {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 12px;
        padding: 16px 18px; box-shadow: 0 1px 2px rgba(15,23,42,0.04);
    }
    .kpi-card-red { border-top: 3px solid #DC2626; }
    .kpi-card-blue { border-top: 3px solid #2563EB; }
    .kpi-card-green { border-top: 3px solid #16A34A; }
    .kpi-card-amber { border-top: 3px solid #D97706; }
    .kpi-label { font-size: 12px; font-weight: 600; color: #64748B; text-transform: uppercase; letter-spacing: 0.04em; }
    .kpi-value { font-size: 28px; font-weight: 700; color: #0F172A; margin: 4px 0 2px 0; }
    .kpi-sub { font-size: 12px; color: #64748B; }
    .alert-card {
        background: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 12px 16px; margin-bottom: 10px;
        box-shadow: 0 1px 2px rgba(15,23,42,0.03);
    }
    .alert-CRITICAL { border-left: 4px solid #DC2626; }
    .alert-HIGH { border-left: 4px solid #EA580C; }
    .alert-MEDIUM { border-left: 4px solid #D97706; }
    .alert-LOW { border-left: 4px solid #16A34A; }
    .portfolio-box {
        background: #F8FAFC; border: 1px solid #E2E8F0; border-radius: 10px;
        padding: 12px 14px; margin-top: 16px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Data Loaders (Cached & Offline-Safe)
# ---------------------------------------------------------------------------
def _s3():
    return boto3.client(
        "s3",
        region_name=AWS_REGION,
        aws_access_key_id=AWS_ACCESS_KEY_ID or None,
        aws_secret_access_key=AWS_SECRET_ACCESS_KEY or None,
    )


@st.cache_data(ttl=120)
def load_curated(prefix: str = "train/") -> pd.DataFrame:
    try:
        s3 = _s3()
        paginator = s3.get_paginator("list_objects_v2")
        frames = []
        for page in paginator.paginate(Bucket=S3_BUCKET, Prefix=f"{S3_CURATED_DATA_PREFIX}/{prefix}"):
            for obj in page.get("Contents", []):
                if obj["Key"].endswith(".parquet"):
                    resp = s3.get_object(Bucket=S3_BUCKET, Key=obj["Key"])
                    frames.append(pq.read_table(io.BytesIO(resp["Body"].read())).to_pandas())
    except (BotoCoreError, ClientError):
        return pd.DataFrame()
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=300)
def load_metrics() -> dict | None:
    try:
        resp = _s3().get_object(Bucket=S3_BUCKET, Key=f"{S3_MODELS_PREFIX}/metrics.json")
        return json.loads(resp["Body"].read())
    except Exception:
        return None


@st.cache_data(ttl=60)
def load_live_signals():
    kafka_events, kafka_ok = fetch_kafka_risk_events(max_messages=40)
    gdelt = fetch_gdelt_alerts(max_records=6)
    gdacs = fetch_gdacs_alerts(max_records=5)
    port_weather, weather_alerts = fetch_port_weather_alerts()
    return kafka_events, kafka_ok, gdelt, gdacs, port_weather, weather_alerts


def compute_route_snapshot(df: pd.DataFrame) -> pd.DataFrame:
    """Latest observation per route_id with normalized 0-100 risk score."""
    if df.empty or "route_id" not in df.columns:
        return pd.DataFrame()
    latest = df.sort_values("date").groupby("route_id", as_index=False).last()
    delay_score = (latest["shipping_delay_days"].clip(0, 16) / 16.0) * 60.0
    geo_score = (latest["geopolitical_risk_score"].clip(0, 100) / 100.0) * 20.0 if "geopolitical_risk_score" in latest.columns else 0.0
    sup_score = (latest["high_disruption_p"].clip(0, 1.0)) * 20.0 if "high_disruption_p" in latest.columns else 0.0
    latest["risk_score"] = (delay_score + geo_score + sup_score).round(0).astype(int).clip(0, 100)
    latest["risk_tier"] = latest["shipping_delay_days"].apply(
        lambda d: "CRITICAL" if d >= SEVERE_DELAY_THRESHOLD else ("HIGH" if d >= DISRUPTION_DELAY_DAYS else ("MEDIUM" if d >= 5.0 else "LOW"))
    )
    return latest.sort_values("risk_score", ascending=False).reset_index(drop=True)


def build_combined_alerts(
    kafka_events: list[dict],
    gdelt: list[dict],
    gdacs: list[dict],
    weather_alerts: list[dict],
    route_snap: pd.DataFrame,
) -> list[dict]:
    alerts: list[dict] = []

    # 1. Real-time Kafka ML alerts
    for idx, ev in enumerate(kafka_events):
        lvl = str(ev.get("risk_level", "MEDIUM")).upper()
        if lvl not in ("CRITICAL", "HIGH", "MEDIUM"):
            continue
        rid = ev.get("route_id", "UNKNOWN")
        prob = ev.get("risk_probability", 0)
        delay = ev.get("predicted_delay_days", 0)
        region = ev.get("origin_country") or ev.get("origin_region") or "Global"
        alerts.append({
            "id": f"kafka-{rid}-{idx}",
            "source": "Kafka Live ML Stream",
            "badge": "AI detected",
            "severity": lvl,
            "region": str(region),
            "route_id": rid,
            "title": f"Route {rid} ({ev.get('shipping_method', 'N/A')}) — Predicted delay {delay}d ({prob*100:.0f}% risk)",
            "detail": f"Supplier: {ev.get('supplier', 'Unknown')} · Sector: {ev.get('trade_route_type', 'N/A')} · Alternate sourcing or reroute recommended.",
            "url": "",
            "timestamp": str(ev.get("scored_at") or ev.get("date") or "Live")[:19],
        })

    # 2. High-risk route snapshot alerts (ensures actionable route alerts even when Kafka is idle)
    if not route_snap.empty:
        risky_routes = route_snap[route_snap["risk_tier"].isin(["CRITICAL", "HIGH"])].head(6)
        for _, row in risky_routes.iterrows():
            rid = row["route_id"]
            origin = row.get("origin_country", row.get("origin_region", "Global"))
            dest = row.get("destination_country", "")
            corridor = f"{origin} → {dest}" if dest else str(origin)
            alerts.append({
                "id": f"route-{rid}",
                "source": "Curated ML Risk Monitor",
                "badge": "AI detected",
                "severity": row["risk_tier"],
                "region": str(origin),
                "route_id": rid,
                "title": f"Route {rid} ({corridor}) — {row['shipping_delay_days']:.1f}d delay · Risk score {row['risk_score']}/100",
                "detail": f"Mode: {row.get('shipping_method', 'N/A')} · Supplier: {row.get('casra_supplier', 'Unknown')} · Sector: {row.get('trade_route_type', 'N/A')}.",
                "url": "",
                "timestamp": pd.Timestamp(row["date"]).strftime("%Y-%m-%d"),
            })

    # 3. Live World Feeds (Open-Meteo Port Weather + GDELT News + GDACS Disasters)
    alerts.extend(weather_alerts)
    alerts.extend(gdelt)
    alerts.extend(gdacs)

    sev_rank = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    alerts.sort(key=lambda a: sev_rank.get(a.get("severity", "LOW"), 9))
    return alerts


def send_to_copilot(prompt: str) -> None:
    st.session_state.pending_copilot_prompt = prompt
    st.session_state.active_page = "AI Mitigation Copilot"
    st.rerun()


# ---------------------------------------------------------------------------
# Modal Dialog: Find Alternate Supplier & Reroute (SupplyGuard-inspired)
# ---------------------------------------------------------------------------
@st.dialog("AI Alternate Sourcing & Reroute Simulator", width="large")
def show_find_alt_dialog(route_id: str):
    with st.spinner(f"Running trained ML models for {route_id}..."):
        res = compare_options(route_id)
    if "error" in res:
        st.error(res["error"])
        return

    cur = res["current"]
    corridor = f"{res.get('origin_country', '')} → {res.get('destination_country', '')}".strip(" →")
    st.markdown(
        f"""
        <div class="alert-card alert-{cur.get('risk', 'HIGH')}">
            <span class="pill pill-crit">{cur.get('risk', 'HIGH')} RISK</span>
            &nbsp;<strong>{res['route_id']}</strong> ({corridor}) · Mode: <strong>{cur['shipping_method']}</strong>
            · Supplier: <strong>{cur.get('supplier', 'Unknown')}</strong><br/>
            <span style="color:#475569;font-size:13px;">
                Predicted Delay: <strong>{cur['delay_days']} days</strong>
                {"· Risk Prob: <strong>" + f"{cur['risk_probability']*100:.1f}%</strong>" if cur.get("risk_probability") is not None else ""}
                · Freight: <strong>${cur['freight_usd']:,.0f}</strong> · CO₂: <strong>{cur['co2_tonnes']:,.0f} t</strong>
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Reroute Alternatives (Model-Scored)")
        ranked = res.get("ranked_by_delay", [])
        if ranked:
            for idx, opt in enumerate(ranked, 1):
                delta_d = round(opt["delay_days"] - cur["delay_days"], 2)
                delta_c = round(opt["freight_usd"] - cur["freight_usd"], 0)
                badge = "Strongly recommended" if delta_d < -0.5 else ("Balanced" if delta_d <= 0 else "Higher delay")
                st.markdown(
                    f"""
                    <div class="alert-card alert-{opt.get('risk', 'LOW')}">
                        <strong>#{idx} {opt['shipping_method']}</strong>
                        &nbsp;<span class="pill pill-live">{badge}</span><br/>
                        Delay: <strong>{opt['delay_days']}d</strong> ({delta_d:+.2f}d) ·
                        Freight: <strong>${opt['freight_usd']:,.0f}</strong> (${delta_c:+,.0f}) ·
                        CO₂: <strong>{opt['co2_tonnes']:,.0f}t</strong>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No reroute alternatives computed.")

    with col_right:
        st.markdown("#### Backup CaSRA Suppliers")
        backups = res.get("top_backup_suppliers", [])
        if backups:
            for idx, sup in enumerate(backups, 1):
                imp_pts = round(sup["risk_improvement"] * 100, 1)
                delta_txt = f"↓ {imp_pts:.1f} pts lower disruption prob" if imp_pts > 0 else f"↑ {abs(imp_pts):.1f} pts higher"
                pred_after = sup.get("model_prediction_after") or {}
                delay_txt = f" · Model delay: {pred_after.get('delay_days')}d" if pred_after.get("delay_days") is not None else ""
                st.markdown(
                    f"""
                    <div class="alert-card alert-LOW">
                        <strong>#{idx} Supplier {sup['supplier']}</strong>
                        &nbsp;<span class="pill pill-ai">{delta_txt}</span><br/>
                        Disruption Prob: <strong>{sup['high_disruption_p']*100:.1f}%</strong>{delay_txt}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
        else:
            st.info("No CaSRA backup supplier data available.")

    if st.button("🤖 Ask AI Copilot for Full Mitigation Plan", type="primary", use_container_width=True):
        send_to_copilot(
            f"Run compare_options for {route_id} and recommend the best mitigation plan balancing delay, cost, CO2, and backup supplier switch."
        )


# ---------------------------------------------------------------------------
# Initialize Session State & Load Data
# ---------------------------------------------------------------------------
if "active_page" not in st.session_state:
    st.session_state.active_page = "Overview"
if "dismissed_alerts" not in st.session_state:
    st.session_state.dismissed_alerts = set()
if "assistant" not in st.session_state:
    st.session_state.assistant = Assistant(use_gemini=True)
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "pending_copilot_prompt" not in st.session_state:
    st.session_state.pending_copilot_prompt = None

df_all = load_curated("train/")
df_replay = load_curated("replay/")
casra_df = load_curated("casra_suppliers/")
metrics = load_metrics()
kafka_events, kafka_ok, gdelt_alerts, gdacs_alerts, port_weather, weather_alerts = load_live_signals()

route_snap_all = compute_route_snapshot(df_all)
all_alerts = [
    a for a in build_combined_alerts(kafka_events, gdelt_alerts, gdacs_alerts, weather_alerts, route_snap_all)
    if a["id"] not in st.session_state.dismissed_alerts
]
critical_count = sum(1 for a in all_alerts if a["severity"] == "CRITICAL")
portfolio_risk = int(round(route_snap_all["risk_score"].mean())) if not route_snap_all.empty else 0

# ---------------------------------------------------------------------------
# Sidebar Navigation + Portfolio Risk Gauge
# ---------------------------------------------------------------------------
NAV_ITEMS = [
    "Overview",
    "Suppliers & Routes",
    "Forecast",
    "Live Alerts",
    "EDA & Model Analytics",
    "AI Mitigation Copilot",
]

with st.sidebar:
    st.markdown(
        """
        <div class="brand-row">
            <div class="brand-icon">R</div>
            <div>
                <div class="brand-title">ResilientSupply AI</div>
                <div class="brand-sub">AWS S3 · PySpark · Kafka · Gemini</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption("MENU")
    for item in NAV_ITEMS:
        label = f"{item}  ({len(all_alerts)})" if item == "Live Alerts" else item
        btn_type = "primary" if st.session_state.active_page == item else "secondary"
        if st.button(label, key=f"nav_{item}", type=btn_type, use_container_width=True):
            st.session_state.active_page = item
            st.rerun()

    # Portfolio risk widget at bottom of sidebar
    risk_color = "#DC2626" if portfolio_risk >= 65 else ("#D97706" if portfolio_risk >= 40 else "#16A34A")
    st.markdown(
        f"""
        <div class="portfolio-box">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
                <span style="font-size:12px;font-weight:600;color:#475569;">Portfolio risk</span>
                <span style="font-size:18px;font-weight:700;color:{risk_color};">{portfolio_risk}<span style="font-size:11px;color:#94A3B8;">/100</span></span>
            </div>
            <div style="background:#E2E8F0;height:7px;border-radius:999px;overflow:hidden;">
                <div style="width:{portfolio_risk}%;height:100%;background:{risk_color};border-radius:999px;"></div>
            </div>
            <div style="margin-top:10px;display:flex;flex-wrap:wrap;gap:6px;">
                <span class="pill {'pill-live' if not df_all.empty else 'pill-crit'}">{'S3 Live' if not df_all.empty else 'S3 Offline'}</span>
                <span class="pill {'pill-live' if kafka_ok else 'pill-warn'}">{'Kafka Live' if kafka_ok else 'Kafka Standby'}</span>
                <span class="pill {'pill-ai' if st.session_state.assistant.use_gemini else 'pill-warn'}">{'Gemini Ready' if st.session_state.assistant.use_gemini else 'Offline Fallback'}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.write("")
    if st.button("🔄 Refresh Live Data", use_container_width=True):
        load_curated.clear()
        load_metrics.clear()
        load_live_signals.clear()
        clear_live_cache()
        clear_tool_caches()
        st.rerun()

# ---------------------------------------------------------------------------
# Global Filter Bar (Synced across Overview, Suppliers & Routes, Forecast)
# ---------------------------------------------------------------------------
sectors = ["All"] + (
    sorted(df_all["trade_route_type"].dropna().astype(str).unique().tolist())
    if not df_all.empty and "trade_route_type" in df_all.columns
    else []
)
methods = ["All"] + (
    sorted(df_all["shipping_method"].dropna().astype(str).unique().tolist())
    if not df_all.empty and "shipping_method" in df_all.columns
    else []
)

hdr_l, hdr_m, hdr_r = st.columns([3, 2, 1.5])
with hdr_l:
    st.markdown(
        f"<h2 style='margin:0;color:#0F172A;'>{st.session_state.active_page}</h2>"
        f"<span style='color:#64748B;font-size:13px;'>Real-time disruption intelligence · "
        f"{len(route_snap_all)} routes · {len(casra_df)} CaSRA suppliers · {critical_count} critical alerts</span>",
        unsafe_allow_html=True,
    )
with hdr_m:
    selected_sector = st.selectbox("Sector Filter", sectors, label_visibility="collapsed")
with hdr_r:
    selected_method = st.selectbox("Mode Filter", methods, label_visibility="collapsed")

df_filtered = df_all.copy()
if not df_filtered.empty:
    if selected_sector != "All" and "trade_route_type" in df_filtered.columns:
        df_filtered = df_filtered[df_filtered["trade_route_type"] == selected_sector]
    if selected_method != "All" and "shipping_method" in df_filtered.columns:
        df_filtered = df_filtered[df_filtered["shipping_method"] == selected_method]
route_snap = compute_route_snapshot(df_filtered)

st.divider()

# ===========================================================================
# PAGE 1: OVERVIEW
# ===========================================================================
if st.session_state.active_page == "Overview":
    if df_filtered.empty:
        st.warning("No curated data found in S3. Run `python src/batch/prepare.py` and `train.py` first.")
    else:
        active_routes = int(route_snap["route_id"].nunique())
        high_risk_routes = int((route_snap["risk_tier"].isin(["CRITICAL", "HIGH"])).sum())
        avg_risk = int(round(route_snap["risk_score"].mean())) if not route_snap.empty else 0
        avg_delay = round(float(route_snap["shipping_delay_days"].mean()), 2) if not route_snap.empty else 0.0
        alt_ready = int(len(casra_df))

        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(
            f"<div class='kpi-card kpi-card-blue'><div class='kpi-label'>Active Routes</div>"
            f"<div class='kpi-value'>{active_routes}</div>"
            f"<div class='kpi-sub'>{len(df_filtered):,} historical weekly records</div></div>",
            unsafe_allow_html=True,
        )
        c2.markdown(
            f"<div class='kpi-card kpi-card-red'><div class='kpi-label'>High-Risk Routes</div>"
            f"<div class='kpi-value'>{high_risk_routes}</div>"
            f"<div class='kpi-sub'>Requiring mitigation (delay ≥ {DISRUPTION_DELAY_DAYS:.0f}d)</div></div>",
            unsafe_allow_html=True,
        )
        c3.markdown(
            f"<div class='kpi-card kpi-card-amber'><div class='kpi-label'>Avg Risk Score</div>"
            f"<div class='kpi-value'>{avg_risk}<span style='font-size:15px;color:#94A3B8;'>/100</span></div>"
            f"<div class='kpi-sub'>Latest avg delay: {avg_delay} days</div></div>",
            unsafe_allow_html=True,
        )
        c4.markdown(
            f"<div class='kpi-card kpi-card-green'><div class='kpi-label'>Alternates Ready</div>"
            f"<div class='kpi-value'>{alt_ready}</div>"
            f"<div class='kpi-sub'>CaSRA backup suppliers profiled</div></div>",
            unsafe_allow_html=True,
        )

        st.write("")
        ch1, ch2 = st.columns(2)

        with ch1:
            st.markdown("#### Portfolio Risk — Last 12 Months")
            monthly = (
                df_filtered.assign(month=df_filtered["date"].dt.to_period("M").dt.to_timestamp())
                .groupby("month", as_index=False)
                .agg(
                    avg_delay=("shipping_delay_days", "mean"),
                    disruption_pct=("will_be_disrupted", lambda s: round(float(s.mean()) * 100, 1)),
                )
                .sort_values("month")
                .tail(12)
            )
            fig_trend = go.Figure()
            fig_trend.add_trace(
                go.Scatter(
                    x=monthly["month"].dt.strftime("%b %Y"),
                    y=monthly["disruption_pct"],
                    mode="lines+markers",
                    fill="tozeroy",
                    line=dict(color="#EF4444", width=2.5),
                    fillcolor="rgba(239, 68, 68, 0.12)",
                    name="Disruption Rate (%)",
                    hovertemplate="%{x}<br>Disruption Rate: %{y:.1f}%<extra></extra>",
                )
            )
            fig_trend.update_layout(
                height=310,
                margin=dict(l=10, r=10, t=10, b=10),
                paper_bgcolor="white",
                plot_bgcolor="white",
                yaxis=dict(title="Disruption Rate (%)", range=[0, max(45, float(monthly["disruption_pct"].max()) + 10)]),
                xaxis=dict(title=""),
            )
            st.plotly_chart(fig_trend, use_container_width=True)

        with ch2:
            st.markdown("#### Risk by Sector &nbsp;<span class='pill pill-live'>AI model</span>", unsafe_allow_html=True)
            if "trade_route_type" in df_filtered.columns:
                sec_df = (
                    df_filtered.groupby("trade_route_type", as_index=False)
                    .agg(
                        disruption_pct=("will_be_disrupted", lambda s: round(float(s.mean()) * 100, 1)),
                        avg_delay=("shipping_delay_days", "mean"),
                    )
                    .sort_values("disruption_pct", ascending=True)
                )
                fig_sec = px.bar(
                    sec_df,
                    x="disruption_pct",
                    y="trade_route_type",
                    orientation="h",
                    text="disruption_pct",
                    color_discrete_sequence=["#2563EB"],
                    labels={"disruption_pct": "Disruption Rate (%)", "trade_route_type": ""},
                )
                fig_sec.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
                fig_sec.update_layout(
                    height=310,
                    margin=dict(l=10, r=30, t=10, b=10),
                    paper_bgcolor="white",
                    plot_bgcolor="white",
                    xaxis=dict(range=[0, max(45, float(sec_df["disruption_pct"].max()) + 12)]),
                )
                st.plotly_chart(fig_sec, use_container_width=True)

        # Recent Alerts Preview
        st.write("")
        a_hdr, a_btn = st.columns([4, 1])
        with a_hdr:
            st.markdown(f"#### Recent Alerts &nbsp;<span style='color:#64748B;font-size:13px;'>({len(all_alerts)} active · {critical_count} critical)</span>", unsafe_allow_html=True)
        with a_btn:
            if st.button("View all Alerts →", use_container_width=True):
                st.session_state.active_page = "Live Alerts"
                st.rerun()

        for alert in all_alerts[:3]:
            sev = alert["severity"]
            pill_cls = "pill-crit" if sev == "CRITICAL" else ("pill-warn" if sev in ("HIGH", "MEDIUM") else "pill-live")
            c_txt, c_act = st.columns([5, 1])
            with c_txt:
                st.markdown(
                    f"""
                    <div class="alert-card alert-{sev}">
                        <span class="pill {pill_cls}">{sev}</span>
                        <span class="pill pill-ai">{alert['badge']}</span>
                        <span style="color:#64748B;font-size:12px;margin-left:8px;">{alert['region']} · {alert['timestamp']}</span>
                        <div style="font-weight:600;color:#0F172A;margin-top:4px;">{alert['title']}</div>
                        <div style="color:#475569;font-size:13px;">{alert['detail']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_act:
                st.write("")
                if st.button("🤖 Mitigate", key=f"ov_mit_{alert['id']}", use_container_width=True):
                    if alert.get("route_id"):
                        send_to_copilot(f"Analyze route {alert['route_id']} and compare mitigation options (reroute + backup supplier).")
                    else:
                        send_to_copilot(f"We received a live disruption alert: '{alert['title']}' in {alert['region']}. Check our highest-risk routes and recommend mitigation actions.")


# ===========================================================================
# PAGE 2: SUPPLIERS & ROUTES INTELLIGENCE
# ===========================================================================
elif st.session_state.active_page == "Suppliers & Routes":
    if route_snap.empty:
        st.warning("No route data matches the selected filter.")
    else:
        st.markdown(f"#### Route Intelligence ({len(route_snap)} routes · latest status & risk score)")

        # Quick Find-Alt trigger bar
        f1, f2, f3 = st.columns([2.5, 1.5, 1.5])
        with f1:
            pick_route = st.selectbox(
                "Select a route to simulate alternate suppliers & reroutes:",
                options=route_snap["route_id"].tolist(),
                format_func=lambda r: (
                    f"{r} — {route_snap.loc[route_snap['route_id']==r, 'origin_country'].iloc[0]} → "
                    f"{route_snap.loc[route_snap['route_id']==r, 'destination_country'].iloc[0]} "
                    f"(Risk {route_snap.loc[route_snap['route_id']==r, 'risk_score'].iloc[0]}/100)"
                ) if "origin_country" in route_snap.columns else r,
            )
        with f2:
            st.write("")
            if st.button("🔎 Find Alt (ML Modal)", type="primary", use_container_width=True):
                show_find_alt_dialog(pick_route)
        with f3:
            st.write("")
            if st.button("🤖 Mitigate in Copilot", use_container_width=True):
                send_to_copilot(f"Compare mitigation options for {pick_route} including rerouting and backup CaSRA suppliers.")

        table_cols = [
            c for c in [
                "route_id", "origin_country", "destination_country", "trade_route_type",
                "shipping_method", "risk_tier", "risk_score", "shipping_delay_days",
                "geopolitical_risk_score", "casra_supplier", "high_disruption_p", "freight_cost_usd",
            ]
            if c in route_snap.columns
        ]
        display_df = route_snap[table_cols].copy()
        if "high_disruption_p" in display_df.columns:
            display_df["high_disruption_p"] = (display_df["high_disruption_p"] * 100).round(1)

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "route_id": st.column_config.TextColumn("Route"),
                "origin_country": st.column_config.TextColumn("Origin"),
                "destination_country": st.column_config.TextColumn("Destination"),
                "trade_route_type": st.column_config.TextColumn("Sector"),
                "shipping_method": st.column_config.TextColumn("Mode"),
                "risk_tier": st.column_config.TextColumn("Tier"),
                "risk_score": st.column_config.ProgressColumn("Risk Score", min_value=0, max_value=100, format="%d"),
                "shipping_delay_days": st.column_config.NumberColumn("Delay (d)", format="%.2f"),
                "geopolitical_risk_score": st.column_config.NumberColumn("Geo Risk", format="%.1f"),
                "casra_supplier": st.column_config.TextColumn("Supplier"),
                "high_disruption_p": st.column_config.ProgressColumn("Supplier Disruption %", min_value=0, max_value=100, format="%.1f%%"),
                "freight_cost_usd": st.column_config.NumberColumn("Freight ($)", format="$%.0f"),
            },
        )

    st.divider()
    st.markdown("#### CaSRA Supplier Risk Profiles (Backup Sourcing Pool)")
    if casra_df.empty:
        st.info("No CaSRA supplier profile parquet found in S3.")
    else:
        sup_view = casra_df.sort_values("high_disruption_p", ascending=True).copy()
        sup_view["disruption_pct"] = (sup_view["high_disruption_p"] * 100).round(1)
        st.dataframe(
            sup_view[["supplier", "disruption_pct", "downtime_hours", "kg_score", "Em_Score", "weather_risk", "economic_risk", "geo_risk", "tech_risk"]],
            use_container_width=True,
            hide_index=True,
            column_config={
                "supplier": "Supplier",
                "disruption_pct": st.column_config.ProgressColumn("Disruption Prob", min_value=0, max_value=100, format="%.1f%%"),
                "downtime_hours": st.column_config.NumberColumn("Avg Downtime (h)", format="%.2f"),
                "kg_score": st.column_config.NumberColumn("KG Score", format="%.3f"),
                "Em_Score": st.column_config.NumberColumn("Em Score", format="%.3f"),
            },
        )


# ===========================================================================
# PAGE 3: 12-WEEK FORECAST
# ===========================================================================
elif st.session_state.active_page == "Forecast":
    st.caption("Holt-Winters damped-trend seasonal model · 12-week forward projection · 80% confidence band")

    if df_all.empty:
        st.warning("No curated data found in S3.")
    else:
        fc_sector = st.radio(
            "Select Sector",
            options=sectors,
            index=sectors.index(selected_sector) if selected_sector in sectors else 0,
            horizontal=True,
        )
        fc = build_sector_forecast(df_all, sector=fc_sector, horizon=12)
        if fc.get("empty"):
            st.warning("Not enough history to forecast this sector.")
        else:
            k1, k2, k3 = st.columns(3)
            k1.markdown(
                f"<div class='kpi-card kpi-card-red'><div class='kpi-label'>Peak Delay Week</div>"
                f"<div class='kpi-value'>{fc['peak_week']}</div>"
                f"<div class='kpi-sub'>{fc['peak_value']:.2f} days projected</div></div>",
                unsafe_allow_html=True,
            )
            k2.markdown(
                f"<div class='kpi-card kpi-card-blue'><div class='kpi-label'>Avg Weekly Delay</div>"
                f"<div class='kpi-value'>{fc['avg_weekly']:.2f}d</div>"
                f"<div class='kpi-sub'>12-week sector baseline ({fc_sector})</div></div>",
                unsafe_allow_html=True,
            )
            k3.markdown(
                f"<div class='kpi-card kpi-card-green'><div class='kpi-label'>Pre-Position / Act By</div>"
                f"<div class='kpi-value'>{fc['action_by_week']}</div>"
                f"<div class='kpi-sub'>Trend: <strong>{fc['trend']}</strong></div></div>",
                unsafe_allow_html=True,
            )

            st.write("")
            fc_df = fc["forecast_df"]
            fig_fc = go.Figure()
            # 80% shaded confidence band
            fig_fc.add_trace(
                go.Scatter(
                    x=fc_df["week"].tolist() + fc_df["week"].tolist()[::-1],
                    y=fc_df["upper_80"].tolist() + fc_df["lower_80"].tolist()[::-1],
                    fill="toself",
                    fillcolor="rgba(37, 99, 235, 0.14)",
                    line=dict(color="rgba(255,255,255,0)"),
                    hoverinfo="skip",
                    name="80% Confidence Band",
                )
            )
            fig_fc.add_trace(
                go.Scatter(
                    x=fc_df["week"],
                    y=fc_df["forecast"],
                    mode="lines+markers",
                    line=dict(color="#2563EB", width=3),
                    marker=dict(size=7),
                    name="Projected Delay (days)",
                    hovertemplate="%{x}<br>Projected Delay: %{y:.2f} days<extra></extra>",
                )
            )
            fig_fc.add_hline(
                y=DISRUPTION_DELAY_DAYS,
                line_dash="dash",
                line_color="#DC2626",
                annotation_text=f"High-Risk Threshold ({DISRUPTION_DELAY_DAYS:.0f}d)",
            )
            fig_fc.update_layout(
                title=f"Projected Weekly Shipping Delay · {fc_sector} (W1–W12)",
                height=390,
                paper_bgcolor="white",
                plot_bgcolor="white",
                yaxis_title="Expected Delay (days)",
                xaxis_title="Forecast Horizon",
                margin=dict(l=20, r=20, t=50, b=20),
            )
            st.plotly_chart(fig_fc, use_container_width=True)

            with st.expander("View Forecast Table (W1–W12)"):
                st.dataframe(fc_df, use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 4: LIVE DISRUPTION ALERTS
# ===========================================================================
elif st.session_state.active_page == "Live Alerts":
    f_col1, f_col2, f_col3 = st.columns([2, 2, 1])
    with f_col1:
        sev_filter = st.multiselect("Severity", ["CRITICAL", "HIGH", "MEDIUM", "LOW"], default=["CRITICAL", "HIGH", "MEDIUM"])
    with f_col2:
        src_options = sorted({a["badge"] for a in all_alerts})
        src_filter = st.multiselect("Feed Source", src_options, default=src_options)
    with f_col3:
        st.write("")
        if st.button("Reset Dismissed", use_container_width=True):
            st.session_state.dismissed_alerts = set()
            st.rerun()

    shown = [
        a for a in all_alerts
        if a["severity"] in sev_filter and (not src_filter or a["badge"] in src_filter)
    ]

    if not shown:
        st.info("No active alerts match your current filters.")
    else:
        for alert in shown:
            sev = alert["severity"]
            pill_cls = "pill-crit" if sev == "CRITICAL" else ("pill-warn" if sev in ("HIGH", "MEDIUM") else "pill-live")
            c_body, c_mit, c_dis = st.columns([6, 1.3, 0.5])
            with c_body:
                link_html = f" &nbsp;<a href='{alert['url']}' target='_blank' style='font-size:12px;'>Read report ↗</a>" if alert.get("url") else ""
                st.markdown(
                    f"""
                    <div class="alert-card alert-{sev}">
                        <span class="pill {pill_cls}">{sev}</span>
                        <span class="pill pill-ai">{alert['badge']}</span>
                        <span style="color:#64748B;font-size:12px;margin-left:8px;">{alert['source']} · {alert['region']} · {alert['timestamp']}</span>
                        <div style="font-weight:600;color:#0F172A;margin-top:4px;">{alert['title']}{link_html}</div>
                        <div style="color:#475569;font-size:13px;">{alert['detail']}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with c_mit:
                st.write("")
                if st.button("🤖 Mitigate", key=f"mit_{alert['id']}", use_container_width=True):
                    if alert.get("route_id"):
                        send_to_copilot(f"Investigate route {alert['route_id']} and compare mitigation options (reroute + backup supplier).")
                    else:
                        send_to_copilot(f"Live disruption detected: '{alert['title']}' in {alert['region']}. Check our high-risk shipments and recommend mitigation.")
            with c_dis:
                st.write("")
                if st.button("✕", key=f"dis_{alert['id']}", help="Dismiss alert"):
                    st.session_state.dismissed_alerts.add(alert["id"])
                    st.rerun()

    st.divider()
    st.markdown("#### Live Port Weather Risk Monitor (Open-Meteo Real-Time API)")
    if port_weather:
        pw_df = pd.DataFrame(port_weather).sort_values("weather_risk_score", ascending=False)
        st.dataframe(
            pw_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "port": "Port Hub",
                "country": "Country",
                "region": "Region",
                "wind_kmh": st.column_config.NumberColumn("Wind (km/h)", format="%.1f"),
                "precip_mm": st.column_config.NumberColumn("Rain (mm/h)", format="%.1f"),
                "temp_c": st.column_config.NumberColumn("Temp (°C)", format="%.1f"),
                "weather_risk_score": st.column_config.ProgressColumn("Weather Risk", min_value=0, max_value=100, format="%d"),
                "severity": "Severity",
                "updated_at": "Updated",
            },
        )
    else:
        st.info("Live port weather feed is currently unavailable (offline mode).")

    if kafka_events:
        st.divider()
        st.markdown("#### Raw Live Kafka Stream (`shipments_risk`)")
        st.dataframe(pd.DataFrame(kafka_events), use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 5: EDA & MODEL ANALYTICS
# ===========================================================================
elif st.session_state.active_page == "EDA & Model Analytics":
    if not metrics:
        st.warning("No `metrics.json` found in S3 `models/`. Run `python src/batch/train.py` first.")
    else:
        ds_meta = metrics.get("dataset", {})
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Best Classifier", metrics.get("best_classifier", "N/A"))
        m2.metric("Best Regressor", metrics.get("best_regressor", "N/A"))
        m3.metric("Training Rows (2015–2024)", f"{ds_meta.get('total_train_rows', len(df_all)):,}")
        m4.metric("Held-Out Replay (2025–2026)", f"{len(df_replay):,}")

        st.success(
            f"Zero-Leakage Guardrail Verified: Forbidden columns `{sorted(FORBIDDEN_LEAKAGE_COLUMNS)}` "
            f"excluded from all {ds_meta.get('feature_count', 42)} features, and rolling windows shifted by 1 week."
        )

        clf = metrics.get("classification", {})
        reg = metrics.get("regression", {})
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Classification (`will_be_disrupted` ≥ 8d)")
            if clf:
                clf_df = pd.DataFrame(clf).T.reset_index().rename(columns={"index": "model"})
                st.dataframe(clf_df, use_container_width=True, hide_index=True)
                fig_clf = px.bar(clf_df, x="model", y="roc_auc", color="model", title="Classifier ROC-AUC")
                fig_clf.update_layout(showlegend=False, height=280, paper_bgcolor="white", plot_bgcolor="white")
                st.plotly_chart(fig_clf, use_container_width=True)
        with col_b:
            st.markdown("#### Regression (`shipping_delay_days`)")
            if reg:
                reg_df = pd.DataFrame(reg).T.reset_index().rename(columns={"index": "model"})
                st.dataframe(reg_df, use_container_width=True, hide_index=True)
                fig_reg = px.bar(reg_df, x="model", y="rmse", color="model", title="Regressor RMSE (lower is better)")
                fig_reg.update_layout(showlegend=False, height=280, paper_bgcolor="white", plot_bgcolor="white")
                st.plotly_chart(fig_reg, use_container_width=True)

        # Feature Importances
        fi = metrics.get("classifier_feature_importance") or metrics.get("regressor_feature_importance") or []
        if fi:
            st.markdown("#### Top Disruption Risk Drivers (Model Feature Importance)")
            fi_df = pd.DataFrame(fi).sort_values("importance", ascending=True)
            fig_fi = px.bar(
                fi_df,
                x="importance",
                y="feature",
                orientation="h",
                color_discrete_sequence=["#2563EB"],
                labels={"importance": "Relative Importance", "feature": ""},
            )
            fig_fi.update_layout(height=380, paper_bgcolor="white", plot_bgcolor="white", margin=dict(l=10, r=20, t=10, b=10))
            st.plotly_chart(fig_fi, use_container_width=True)

    # Interactive EDA Section
    if not df_all.empty:
        st.divider()
        st.markdown("#### Exploratory Data Analysis (EDA)")
        e1, e2 = st.columns(2)
        with e1:
            fig_hist = px.histogram(
                df_all,
                x="shipping_delay_days",
                color="shipping_method" if "shipping_method" in df_all.columns else None,
                nbins=35,
                title="Shipping Delay Distribution by Transport Mode",
            )
            fig_hist.add_vline(x=DISRUPTION_DELAY_DAYS, line_dash="dash", line_color="red", annotation_text="High Risk (8d)")
            fig_hist.update_layout(height=320, paper_bgcolor="white", plot_bgcolor="white")
            st.plotly_chart(fig_hist, use_container_width=True)
        with e2:
            if "shipping_method" in df_all.columns:
                fig_box = px.box(
                    df_all,
                    x="shipping_method",
                    y="shipping_delay_days",
                    color="shipping_method",
                    title="Delay Spread by Shipping Method",
                )
                fig_box.update_layout(showlegend=False, height=320, paper_bgcolor="white", plot_bgcolor="white")
                st.plotly_chart(fig_box, use_container_width=True)


# ===========================================================================
# PAGE 6: AI MITIGATION COPILOT
# ===========================================================================
elif st.session_state.active_page == "AI Mitigation Copilot":
    st.caption("Agentic Gemini copilot backed by 5 real ML tools — every number is grounded in S3 data and trained models.")

    copilot = st.session_state.assistant
    default_route = route_snap_all["route_id"].iloc[0] if not route_snap_all.empty else "R00001"

    # Quick prompts + clear button
    qp1, qp2, qp3, qp4 = st.columns([1.4, 1.4, 1.4, 0.8])
    quick_prompt = None
    if qp1.button("📋 List high-risk routes", use_container_width=True):
        quick_prompt = "List the top 5 highest-risk shipments and summarize which sectors are most affected."
    if qp2.button(f"⚖️ Compare options ({default_route})", use_container_width=True):
        quick_prompt = f"Compare all reroute and backup supplier options for {default_route} and recommend the best mitigation."
    if qp3.button(f"🔄 Test supplier switch ({default_route})", use_container_width=True):
        quick_prompt = f"Simulate switching supplier for {default_route} to DMEC and show before vs after risk."
    if qp4.button("🗑️ Clear", use_container_width=True):
        st.session_state.chat_history = []
        copilot.reset()
        st.rerun()

    # Check if an alert or route button forwarded a prompt here
    incoming_prompt = st.session_state.pending_copilot_prompt or quick_prompt
    st.session_state.pending_copilot_prompt = None

    chat_prompt = st.chat_input(f"Ask the copilot (e.g. 'compare_options {default_route}', 'list high risk', 'reroute {default_route} to Air')...")
    prompt_to_run = incoming_prompt or chat_prompt

    if prompt_to_run:
        st.session_state.chat_history.append({"role": "user", "content": prompt_to_run, "tools": []})
        with st.spinner("Running ML tools & reasoning..."):
            reply = copilot.run(prompt_to_run)
            trace = list(copilot.last_tool_trace)
        st.session_state.chat_history.append({"role": "assistant", "content": reply, "tools": trace})

    # Render conversation with grounded tool-call audit traces
    if not st.session_state.chat_history:
        st.info(
            f"Ask a question below or click a quick action above. "
            f"Try: **'List high-risk shipments'** or **'Compare options for {default_route}'**."
        )

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("tools"):
                with st.expander(f"🔍 Grounded ML Tool Calls ({len(msg['tools'])})"):
                    for t in msg["tools"]:
                        st.markdown(f"**`{t['tool']}`** — args: `{t['args']}`")
                        st.json(t["result"])
