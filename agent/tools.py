from __future__ import annotations
import hashlib
import json
from typing import List, Dict, Any, Optional
from langchain.tools import tool


@tool
def compute_severity_score(confidence: float, class_label: str) -> float:
    """Compute a severity score (0-1) for a detected anomaly based on confidence and class."""
    severity_weights = {
        "structural_damage": 1.0,
        "crack": 0.85,
        "corrosion": 0.75,
        "foreign_object": 0.60,
        "vegetation_encroachment": 0.50,
    }
    weight = severity_weights.get(class_label, 0.5)
    return round(confidence * weight, 4)


@tool
def classify_severity_label(score: float) -> str:
    """Return high/medium/low label for a numeric severity score."""
    if score >= 0.75:
        return "high"
    elif score >= 0.45:
        return "medium"
    return "low"


@tool
def rank_sites_by_severity(site_stats: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Rank a list of site stats dicts by composite score.
    Each dict: {site_zone, anomaly_count, max_severity, avg_severity, anomaly_types, gps_lat, gps_lon}
    Returns same list with priority_rank added, sorted ascending by rank.
    """
    def score(s: Dict) -> float:
        return s["max_severity"] * 0.5 + s["avg_severity"] * 0.3 + min(s["anomaly_count"] / 20, 1.0) * 0.2

    ranked = sorted(site_stats, key=score, reverse=True)
    for i, s in enumerate(ranked):
        s["priority_rank"] = i + 1
    return ranked


@tool
def summarize_anomaly_distribution(anomalies: List[Dict[str, Any]]) -> str:
    """Return a human-readable summary of anomaly type distribution."""
    from collections import Counter
    labels = [a.get("class_label", "unknown") for a in anomalies]
    counts = Counter(labels)
    lines = [f"- {label}: {count}" for label, count in counts.most_common()]
    return "Anomaly distribution:\n" + "\n".join(lines)


@tool
def generate_report_hash(report_text: str) -> str:
    """Return SHA-256 hash of report content for audit trail."""
    return hashlib.sha256(report_text.encode()).hexdigest()
