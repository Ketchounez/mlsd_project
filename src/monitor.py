from bisect import bisect_right
from collections import Counter
import math

from src.common import DAY, closed_at, quantile


def bins(rows):
    return [bisect_right((200, 400, 600, 800), row["distance_km"]) for row in rows]


def psi(reference, observed):
    left, right = Counter(reference), Counter(observed)
    total = 0.0
    for index in range(5):
        a = (left[index] + 0.5) / (len(reference) + 2.5)
        b = (right[index] + 0.5) / (len(observed) + 2.5)
        total += (b - a) * math.log(b / a)
    return total


def technical(samples):
    return {
        "n": len(samples),
        "errors": sum(sample["http_status"] >= 500 for sample in samples),
        "degraded": sum(bool(sample["degraded_reason"]) for sample in samples),
        "p95_ms": quantile([sample["latency_ms"] for sample in samples], 0.95) if samples else None,
    }


def cohort(day, samples, as_of_day, cfg):
    as_of_sec = as_of_day * DAY
    arrived = [sample for sample in samples if sample["label_ready_sec"] <= as_of_sec]
    result = {
        "prediction_day": day, "as_of_day": as_of_day, "n": len(samples), "labels_ready": len(arrived),
        "ready_fraction": len(arrived) / len(samples),
        "cohort_closed": closed_at(day, cfg) <= as_of_sec and len(arrived) == len(samples),
        "n_scored": 0, "mae_hours": None, "mean_shortfall_hours": None, "interval_coverage": None,
    }
    if result["cohort_closed"]:
        predictions = [sample for sample in arrived if sample["hours"] is not None]
        n = len(predictions)
        if n:
            result.update({
                "n_scored": n,
                "mae_hours": sum(abs(s["hours"] - s["label"]) for s in predictions) / n,
                "mean_shortfall_hours": sum(max(0, s["label"] - s["hours"]) for s in predictions) / n,
                "interval_coverage": sum(s["low"] <= s["label"] <= s["high"] for s in predictions) / n,
            })
    return result
