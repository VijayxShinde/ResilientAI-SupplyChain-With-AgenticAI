# tests/test_pipeline.py
# Unit tests: schema, zero-leakage guardrails, and ML tool behavior.

import sys
import os
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from schema import (  # noqa: E402
    ALL_FEATURES, ALL_FORBIDDEN, FORBIDDEN_LEAKAGE_COLUMNS,
    CLASSIFICATION_TARGET, REGRESSION_TARGET, assert_no_leakage,
)


def test_no_leakage_columns_in_features():
    """Guardrail: route_status and shipping_delay_days must never be features."""
    leaked = set(ALL_FEATURES) & ALL_FORBIDDEN
    assert leaked == set(), f"Leakage detected: {leaked}"
    assert "route_status" not in ALL_FEATURES
    assert "shipping_delay_days" not in ALL_FEATURES


def test_forbidden_leakage_set():
    assert FORBIDDEN_LEAKAGE_COLUMNS == {"route_status", "shipping_delay_days"}
    assert CLASSIFICATION_TARGET in ALL_FORBIDDEN
    assert REGRESSION_TARGET in ALL_FORBIDDEN


def test_assert_no_leakage_raises():
    try:
        assert_no_leakage(["trade_volume_tonnes", "route_status"])
        assert False, "Should have raised ValueError"
    except ValueError as e:
        assert "DATA LEAKAGE DETECTED" in str(e)


def test_assert_no_leakage_passes():
    # Should not raise
    assert_no_leakage(["trade_volume_tonnes", "freight_cost_usd", "weather_disruption_score"])


def test_agent_tools_offline_shape():
    """Smoke-test that tool functions exist and are callable (returns dict/list)."""
    from agents.tools import (  # noqa: E402
        get_shipment, list_high_risk, simulate_reroute,
        simulate_supplier_switch, compare_options,
    )
    assert callable(get_shipment)
    assert callable(list_high_risk)
    assert callable(simulate_reroute)
    assert callable(simulate_supplier_switch)
    assert callable(compare_options)

    # With no S3 data available, get_shipment should return an error dict, not crash
    result = get_shipment("NONEXISTENT")
    assert isinstance(result, dict)
    assert "error" in result


def test_tool_and_assistant_proto_serialization():
    """Regression test: pandas.Timestamp, numpy scalars, and NaN must serialize into Gemini FunctionResponse."""
    import numpy as np
    import pandas as pd
    import google.generativeai as genai
    from agents.tools import _to_native  # noqa: E402
    from agents.assistant import _sanitize_for_proto  # noqa: E402

    raw = {
        "result": [
            {
                "date": pd.Timestamp("2023-02-05 00:00:00"),
                "route_id": "R00041",
                "shipping_delay_days": np.float64(15.53),
                "will_be_disrupted": np.int64(1),
                "nan_val": float("nan"),
            }
        ]
    }
    cleaned = _sanitize_for_proto(_to_native(raw))
    assert cleaned["result"][0]["date"] == "2023-02-05"
    assert cleaned["result"][0]["nan_val"] is None

    # Must not raise ValueError: Unable to coerce value: Timestamp(...)
    fr = genai.protos.FunctionResponse(name="list_high_risk", response=cleaned)
    assert fr.name == "list_high_risk"


def test_assistant_offline_fallback():
    """Offline assistant should respond gracefully without raising."""
    from agents.assistant import Assistant  # noqa: E402

    bot = Assistant(use_gemini=False)
    reply = bot.run("list high risk")
    assert isinstance(reply, str) and len(reply) > 0


def test_all_features_unique():
    """ALL_FEATURES must not contain duplicate columns."""
    assert len(ALL_FEATURES) == len(set(ALL_FEATURES)), "Duplicate columns in ALL_FEATURES!"


def test_etl_retains_all_routes_and_no_rolling_leakage():
    """ETL must keep all 50 routes, retain casra_supplier, and lag delay_roll_mean_5w by 1 week."""
    from batch.prepare import build_curated_pandas  # noqa: E402

    train_df, replay_df, casra_profile = build_curated_pandas()
    assert train_df["route_id"].nunique() == 50
    assert replay_df["route_id"].nunique() == 50
    assert len(train_df) > 20000
    assert len(replay_df) > 4000
    assert "casra_supplier" in train_df.columns
    assert "origin_country" in train_df.columns
    assert len(casra_profile) == 9

    # Verify first observation of any route has lagged rolling mean == 0.0 (not its own delay!)
    r1 = train_df[train_df["route_id"] == "R00001"].sort_values("date")
    assert r1.iloc[0]["delay_roll_mean_5w"] == 0.0
    assert abs(r1.iloc[1]["delay_roll_mean_5w"] - r1.iloc[0]["shipping_delay_days"]) < 1e-6


def test_forecast_12_week_confidence_bands():
    """Holt-Winters 12-week forecast must produce valid ordered 80% confidence bands."""
    from analytics.forecast import build_sector_forecast  # noqa: E402
    from batch.prepare import build_curated_pandas  # noqa: E402

    train_df, _, _ = build_curated_pandas()
    fc = build_sector_forecast(train_df, sector="All", horizon=12)
    assert fc["empty"] is False
    fdf = fc["forecast_df"]
    assert len(fdf) == 12
    assert (fdf["lower_80"] <= fdf["forecast"]).all()
    assert (fdf["forecast"] <= fdf["upper_80"]).all()
    assert fc["peak_week"].startswith("W")


def test_stream_risk_level_classifier():
    from streaming.stream_score import classify_risk_level  # noqa: E402

    assert classify_risk_level(0.9, 13.0) == "CRITICAL"
    assert classify_risk_level(0.8, 9.0) == "HIGH"
    assert classify_risk_level(0.5, 4.0) == "MEDIUM"
    assert classify_risk_level(0.2, 2.0) == "LOW"
