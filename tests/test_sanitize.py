import json
import math
import sys
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.utils.sanitize import sanitize_floats
from backend.schemas.insights import WeeklyForecastSummary


def test_non_finite_floats_become_none():
    assert sanitize_floats(float('inf')) is None
    assert sanitize_floats(float('-inf')) is None
    assert sanitize_floats(float('nan')) is None


def test_other_values_are_unchanged():
    payload = {"a": 1.5, "b": 0.0, "c": 3, "d": "Infinity", "e": None, "f": True}
    assert sanitize_floats(payload) == payload


def test_nested_structures_are_sanitized():
    payload = {"summary": {"ratio": float('inf'), "avg": 2.0}, "points": [1.0, float('nan'), {"y": float('-inf')}]}
    assert sanitize_floats(payload) == {"summary": {"ratio": None, "avg": 2.0}, "points": [1.0, None, {"y": None}]}


def test_infinity_artifact_serializes_as_strict_json():
    # Same shape as the S3 artifact that caused the 500 on /api/insights/weekly
    raw = '{"data_summary": {"forecast_summary": {"news_volume_avg": 0.0, "coverage_ratio": Infinity}}}'
    loaded = json.loads(raw)
    assert math.isinf(loaded["data_summary"]["forecast_summary"]["coverage_ratio"])

    cleaned = sanitize_floats(loaded)
    assert cleaned["data_summary"]["forecast_summary"]["coverage_ratio"] is None
    json.dumps(cleaned, allow_nan=False)  # raises ValueError if any NaN/inf is left


def test_forecast_summary_schema_accepts_null_coverage_ratio():
    summary = WeeklyForecastSummary(
        reddit_volume_avg=134.8, reddit_volume_trend="declining", reddit_volume_change=-11.8,
        reddit_sentiment_avg=-0.5, reddit_sentiment_trend="stable", reddit_sentiment_change=-3.2,
        news_volume_avg=0.0, news_volume_trend="stable", news_volume_change=0.0,
        news_sentiment_avg=-0.4, news_sentiment_trend="declining", news_sentiment_change=-41.9,
        coverage_ratio=None
    )
    assert summary.coverage_ratio is None
