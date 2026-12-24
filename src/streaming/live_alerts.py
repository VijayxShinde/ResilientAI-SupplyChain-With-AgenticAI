"""
live_alerts.py — Real-world live supply-chain disruption feeds + live Kafka risk consumer.

Pulls zero-key, free public disruption signals:
  1. GDELT 2.0 Doc API   — live global port/shipping/strike/tariff/canal disruption news
  2. GDACS RSS/XML       — live cyclones, floods, earthquakes impacting global regions
  3. Open-Meteo API      — live weather/wind conditions at key trade ports for our dataset countries
  4. Kafka shipments_risk — live ML-scored shipment alerts from stream_score.py

Every call uses short timeouts, in-memory TTL caching, and graceful offline fallbacks so
the dashboard never hangs or crashes when offline or when Kafka is not running locally.
"""
import json
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import requests
from config import KAFKA_BOOTSTRAP_SERVERS, KAFKA_TOPIC_RISK  # noqa: E402

_TTL_SECONDS = 300.0
_CACHE: dict[str, tuple[float, list[dict]]] = {}

# Major trade port hubs corresponding to country_metadata.csv
MAJOR_PORT_HUBS = [
    {"port": "Shanghai Port", "country": "China", "region": "East Asia & Pacific", "lat": 31.23, "lon": 121.47},
    {"port": "Nhava Sheva (Mumbai)", "country": "India", "region": "South Asia", "lat": 18.95, "lon": 72.95},
    {"port": "Port of Los Angeles", "country": "United States", "region": "North America", "lat": 33.74, "lon": -118.27},
    {"port": "Port of Hamburg", "country": "Germany", "region": "Europe & Central Asia", "lat": 53.54, "lon": 9.97},
    {"port": "Port of Tokyo", "country": "Japan", "region": "East Asia & Pacific", "lat": 35.63, "lon": 139.78},
    {"port": "Port of Santos", "country": "Brazil", "region": "Latin America & Caribbean", "lat": -23.96, "lon": -46.33},
    {"port": "Port of Felixstowe", "country": "United Kingdom", "region": "Europe & Central Asia", "lat": 51.96, "lon": 1.33},
    {"port": "Port of Le Havre", "country": "France", "region": "Europe & Central Asia", "lat": 49.48, "lon": 0.11},
    {"port": "Port of Vancouver", "country": "Canada", "region": "North America", "lat": 49.29, "lon": -123.11},
    {"port": "Port Botany (Sydney)", "country": "Australia", "region": "East Asia & Pacific", "lat": -33.97, "lon": 151.22},
]


def _get_cached(key: str):
    item = _CACHE.get(key)
    if item and (time.monotonic() - item[0]) < _TTL_SECONDS:
        return item[1]
    return None


def _set_cached(key: str, data: list[dict]) -> list[dict]:
    _CACHE[key] = (time.monotonic(), data)
    return data


def _infer_severity_from_text(text: str) -> str:
    t = text.lower()
    if any(k in t for k in ("blockade", "closed", "shutdown", "war", "attack", "severe", "strike", "hurricane", "typhoon", "canal")):
        return "CRITICAL"
    if any(k in t for k in ("congestion", "delay", "shortage", "tariff", "sanction", "disruption", "storm")):
        return "HIGH"
    return "MEDIUM"


def fetch_gdelt_alerts(max_records: int = 8) -> list[dict]:
    """Fetch recent global supply-chain & port disruption headlines from GDELT 2.0 Doc API."""
    cached = _get_cached("gdelt")
    if cached is not None:
        return cached

    url = "https://api.gdeltproject.org/api/v2/doc/doc"
    params = {
        "query": '("port congestion" OR "supply chain disruption" OR "shipping strike" OR "freight delay" OR "red sea shipping") sourcelang:english',
        "mode": "ArtList",
        "maxrecords": max_records,
        "format": "json",
        "sort": "DateDesc",
    }
    alerts = []
    try:
        resp = requests.get(url, params=params, timeout=5)
        resp.raise_for_status()
        articles = resp.json().get("articles", [])
        for idx, art in enumerate(articles[:max_records]):
            title = (art.get("title") or "").strip()
            if not title:
                continue
            country = art.get("sourcecountry") or "Global"
            seendate = art.get("seendate") or ""
            ts = f"{seendate[:4]}-{seendate[4:6]}-{seendate[6:8]}" if len(seendate) >= 8 else "Live"
            alerts.append({
                "id": f"gdelt-{idx}-{abs(hash(title)) % 100000}",
                "source": "GDELT Live News",
                "badge": "Live World Feed",
                "severity": _infer_severity_from_text(title),
                "region": country,
                "title": title,
                "detail": f"Source: {art.get('domain', 'news')} — click link to inspect disruption report.",
                "url": art.get("url", ""),
                "timestamp": ts,
            })
    except Exception:
        pass
    return _set_cached("gdelt", alerts)


def fetch_gdacs_alerts(max_records: int = 6) -> list[dict]:
    """Fetch active global natural disaster alerts from GDACS RSS feed."""
    cached = _get_cached("gdacs")
    if cached is not None:
        return cached

    alerts = []
    try:
        resp = requests.get("https://www.gdacs.org/xml/rss.xml", timeout=5)
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
        for idx, item in enumerate(root.findall(".//item")[:max_records]):
            title = (item.findtext("title") or "").strip()
            desc = (item.findtext("description") or "").strip()
            link = (item.findtext("link") or "").strip()
            pub = (item.findtext("pubDate") or "Live").strip()
            low_title = title.lower()
            if "red" in low_title:
                sev = "CRITICAL"
            elif "orange" in low_title:
                sev = "HIGH"
            else:
                sev = "MEDIUM"
            alerts.append({
                "id": f"gdacs-{idx}-{abs(hash(title)) % 100000}",
                "source": "GDACS Disaster Feed",
                "badge": "Live World Feed",
                "severity": sev,
                "region": "Global",
                "title": title,
                "detail": desc[:220] + ("..." if len(desc) > 220 else ""),
                "url": link,
                "timestamp": pub[:16],
            })
    except Exception:
        pass
    return _set_cached("gdacs", alerts)


def fetch_port_weather_alerts() -> tuple[list[dict], list[dict]]:
    """Fetch live port weather via Open-Meteo and return (port_statuses, weather_alerts)."""
    cached_status = _get_cached("port_weather_status")
    cached_alerts = _get_cached("port_weather_alerts")
    if cached_status is not None and cached_alerts is not None:
        return cached_status, cached_alerts

    statuses: list[dict] = []
    alerts: list[dict] = []
    try:
        lats = ",".join(str(p["lat"]) for p in MAJOR_PORT_HUBS)
        lons = ",".join(str(p["lon"]) for p in MAJOR_PORT_HUBS)
        resp = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lats,
                "longitude": lons,
                "current": "temperature_2m,precipitation,wind_speed_10m,weather_code",
            },
            timeout=5,
        )
        resp.raise_for_status()
        payload = resp.json()
        items = payload if isinstance(payload, list) else [payload]
        now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

        for hub, entry in zip(MAJOR_PORT_HUBS, items):
            cur = entry.get("current", {})
            wind = float(cur.get("wind_speed_10m") or 0.0)
            precip = float(cur.get("precipitation") or 0.0)
            temp = float(cur.get("temperature_2m") or 0.0)
            # Compute operational weather risk 0..100 from wind + precipitation
            risk_score = min(100, int(round(wind * 1.6 + precip * 8.0)))
            sev = "CRITICAL" if risk_score >= 70 else ("HIGH" if risk_score >= 45 else ("MEDIUM" if risk_score >= 25 else "LOW"))
            statuses.append({
                "port": hub["port"],
                "country": hub["country"],
                "region": hub["region"],
                "wind_kmh": round(wind, 1),
                "precip_mm": round(precip, 1),
                "temp_c": round(temp, 1),
                "weather_risk_score": risk_score,
                "severity": sev,
                "updated_at": now_str,
            })
            if sev in ("CRITICAL", "HIGH"):
                alerts.append({
                    "id": f"weather-{hub['country'].lower().replace(' ', '-')}",
                    "source": "Open-Meteo Port Weather",
                    "badge": "Live Port Weather",
                    "severity": sev,
                    "region": hub["country"],
                    "title": f"Elevated marine weather risk at {hub['port']} ({hub['country']})",
                    "detail": f"Wind {wind:.1f} km/h, precipitation {precip:.1f} mm/h (live weather risk score: {risk_score}/100).",
                    "url": "",
                    "timestamp": now_str,
                })
    except Exception:
        pass

    _set_cached("port_weather_status", statuses)
    _set_cached("port_weather_alerts", alerts)
    return statuses, alerts


def fetch_kafka_risk_events(max_messages: int = 50, timeout_ms: int = 1200) -> tuple[list[dict], bool]:
    """Read the latest scored events from Kafka topic `shipments_risk` without blocking.

    Returns (events_list, kafka_connected_bool).
    """
    try:
        from kafka import KafkaConsumer, TopicPartition

        consumer = KafkaConsumer(
            bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
            request_timeout_ms=2500,
            api_version_auto_timeout_ms=2000,
            consumer_timeout_ms=timeout_ms,
            value_deserializer=lambda b: json.loads(b.decode("utf-8")),
        )
        partitions = consumer.partitions_for_topic(KAFKA_TOPIC_RISK)
        if not partitions:
            consumer.close()
            return [], True

        tps = [TopicPartition(KAFKA_TOPIC_RISK, p) for p in partitions]
        consumer.assign(tps)
        end_offsets = consumer.end_offsets(tps)
        for tp in tps:
            start = max(0, end_offsets[tp] - max_messages)
            consumer.seek(tp, start)

        events = []
        polled = consumer.poll(timeout_ms=timeout_ms, max_records=max_messages)
        for records in polled.values():
            for rec in records:
                if isinstance(rec.value, dict):
                    events.append(rec.value)
        consumer.close()
        events.sort(key=lambda e: str(e.get("scored_at") or e.get("date") or ""), reverse=True)
        return events[:max_messages], True
    except Exception:
        return [], False


def clear_live_cache() -> None:
    _CACHE.clear()
