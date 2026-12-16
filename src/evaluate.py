from collections import defaultdict
import math
import random

from src.common import quantile
from src.train import clip, generic_predict


def measurements(rows, predictions, radius, bounds):
    errors = [pred - row["label"] for row, pred in zip(rows, predictions, strict=True)]
    lows = [clip(pred - radius, bounds) for pred in predictions]
    highs = [clip(pred + radius, bounds) for pred in predictions]
    count = len(errors)
    return {
        "n": count,
        "mae_hours": math.fsum(map(abs, errors)) / count,
        "underestimate_share": sum(error < 0 for error in errors) / count,
        "mean_shortfall_hours": math.fsum(max(0, -error) for error in errors) / count,
        "interval_coverage": sum(lo <= row["label"] <= hi for row, lo, hi in zip(rows, lows, highs)) / count,
        "interval_width_hours": math.fsum(hi - lo for lo, hi in zip(lows, highs)) / count,
    }


def predictions(model, rows, bounds):
    return [clip(generic_predict(model, row), bounds) for row in rows]


def bootstrap_difference(rows, simple, chosen, cfg):
    groups = defaultdict(list)
    for row, a, b in zip(rows, simple, chosen, strict=True):
        groups[row["prediction_day"]].append(abs(a - row["label"]) - abs(b - row["label"]))
    pairs = [(math.fsum(group), len(group)) for group in groups.values()]
    rng = random.Random(cfg["seed"])
    samples = []
    for _ in range(cfg["bootstrap_repeats"]):
        resample = rng.choices(pairs, k=len(pairs))
        samples.append(sum(total for total, _ in resample) / sum(count for _, count in resample))
    return {"definition": "MAE median minus MAE selected, in hours", "unit": "prediction_day",
            "blocks": len(pairs), "repeats": len(samples),
            "low": quantile(samples, 0.025), "high": quantile(samples, 0.975)}


def test_slices(rows, simple, chosen, simple_radius, chosen_radius, bounds, cfg):
    masks = {
        "distance_ge_800": lambda row: row["distance_km"] >= cfg["slices"]["long_km"],
        "rain": lambda row: bool(row["rain"]),
        "asof_load_ge_0.8": lambda row: row["warehouse_load"] is not None
        and row["warehouse_load"] >= cfg["slices"]["high_load"],
    }
    results = {}
    for name, mask in masks.items():
        subset = [(row, a, b) for row, a, b in zip(rows, simple, chosen, strict=True) if mask(row)]
        subset_rows, simple_values, chosen_values = zip(*subset)
        results[name] = {
            "median": measurements(subset_rows, simple_values, simple_radius, bounds),
            "selected": measurements(subset_rows, chosen_values, chosen_radius, bounds),
        }
    return results
