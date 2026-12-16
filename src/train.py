import math
from statistics import median

from src.common import FIELDS, closed_at, quantile, sha, write_json
from src.features import assemble, fit_fill, values


def dataset(orders, snapshot):
    return [
        {**order, **assemble(order, snapshot.lookup(order["warehouse_id"], order["decision_sec"]))}
        for order in orders
    ]


def mature_rows(rows, period, as_of_sec, cfg):
    start, end = period
    in_period = [row for row in rows if start <= row["prediction_day"] < end]
    immature = sum(row["label_ready_sec"] > as_of_sec for row in in_period)
    available = [
        row for row in in_period
        if row["label_ready_sec"] <= as_of_sec and closed_at(row["prediction_day"], cfg) <= as_of_sec
    ]
    audit = {
        "start_day": start, "end_day_exclusive": end, "as_of_sec": as_of_sec,
        "rows": len(in_period), "used": len(available), "excluded_until_cohort_closes": len(in_period) - len(available),
        "label_not_arrived": immature, "first_used_day": min(row["prediction_day"] for row in available),
        "last_used_day": max(row["prediction_day"] for row in available),
        "missing_as_of_load": sum(row["warehouse_load"] is None for row in available),
    }
    return available, audit


def terms_for(kind):
    terms = [(field, None) for field in FIELDS]
    if kind == "spline":
        terms.extend((field, knot) for field, knots in [
            ("distance_km", (250, 500, 750)), ("warehouse_load", (0.25, 0.5, 0.75)),
        ] for knot in knots)
    return terms


def basis(features, field, knot):
    return features[field] if knot is None else max(0.0, features[field] - knot)


def solve(matrix, target):
    equations = [row[:] + [value] for row, value in zip(matrix, target)]
    size = len(target)
    for column in range(size):
        pivot = max(range(column, size), key=lambda row: abs(equations[row][column]))
        equations[column], equations[pivot] = equations[pivot], equations[column]
        scale = equations[column][column]
        equations[column] = [value / scale for value in equations[column]]
        for row in range(size):
            if row != column:
                factor = equations[row][column]
                equations[row] = [
                    value - factor * pivot_value
                    for value, pivot_value in zip(equations[row], equations[column])
                ]
    return [row[-1] for row in equations]


def fit(rows, kind):
    fill = fit_fill(rows)
    labels = [row["label"] for row in rows]
    if kind == "median":
        return {"kind": kind, "fill": fill, "bias": median(labels), "terms": []}
    specifications = terms_for(kind)
    transformed = [values(row, fill) for row in rows]
    columns = [[basis(row, field, knot) for row in transformed] for field, knot in specifications]
    number = len(rows)
    means = [math.fsum(column) / number for column in columns]
    scales = [math.sqrt(math.fsum((value - avg) ** 2 for value in column) / number) or 1.0
              for column, avg in zip(columns, means)]
    standardized = [[(value - avg) / sd for value in column]
                    for column, avg, sd in zip(columns, means, scales)]
    bias = math.fsum(labels) / number
    centered_label = [value - bias for value in labels]
    ridge = 0.5
    matrix = [
        [math.fsum(a * b for a, b in zip(left, right)) + (ridge if i == j else 0)
         for j, right in enumerate(standardized)]
        for i, left in enumerate(standardized)
    ]
    target = [math.fsum(a * b for a, b in zip(column, centered_label)) for column in standardized]
    weights = solve(matrix, target)
    terms = [
        {"field": field, "knot": knot, "mean": avg, "scale": sd, "weight": weight}
        for (field, knot), avg, sd, weight in zip(specifications, means, scales, weights)
    ]
    return {"kind": kind, "fill": fill, "bias": bias, "terms": terms}


def generic_predict(model, row):
    features = values(row, model["fill"])
    result = model["bias"]
    for term in model["terms"]:
        raw = basis(features, term["field"], term["knot"])
        result += term["weight"] * (raw - term["mean"]) / term["scale"]
    return result


def compile_model(model):
    bias = model["bias"]
    linear = [0.0] * len(FIELDS)
    hinges = []
    for term in model["terms"]:
        weight = term["weight"] / term["scale"]
        bias -= weight * term["mean"]
        index = FIELDS.index(term["field"])
        if term["knot"] is None:
            linear[index] = weight
        else:
            hinges.append([index, term["knot"], weight])
    return {"fill": model["fill"], "bias": bias, "linear": linear, "hinges": hinges}


def compiled_predict(model, row):
    load = model["fill"] if row["warehouse_load"] is None else row["warehouse_load"]
    features = (row["distance_km"], load, row["rain"])
    a, b, c = model["linear"]
    result = model["bias"] + a * features[0] + b * features[1] + c * features[2]
    for index, knot, weight in model["hinges"]:
        result += weight * max(0.0, features[index] - knot)
    return result


def clip(value, bounds):
    return max(bounds[0], min(bounds[1], value))


def fit_interval(model, rows, cfg):
    bounds = [cfg["hours"]["minimum"], cfg["hours"]["maximum"]]
    residuals = [abs(row["label"] - clip(generic_predict(model, row), bounds)) for row in rows]
    fraction = min(1.0, math.ceil((len(rows) + 1) * cfg["interval_coverage"]) / len(rows))
    return quantile(residuals, fraction)


def save_bundle(directory, version, runtime, model, radius, cfg, provenance):
    directory.mkdir(parents=True, exist_ok=True)
    artifact = directory / "model.json"
    schema = {"generic": "warehouse/ratio-v1", "compiled": "warehouse/basis-points-v2"}[runtime]
    write_json(artifact, model if runtime == "generic" else compile_model(model))
    manifest = {
        "version": version, "runtime": runtime, "data_schema": schema, "model_schema": "delivery/1",
        "feature_order": list(FIELDS), "input_schema": "order/1", "kind": model["kind"],
        "interval_radius": radius, "bounds": [cfg["hours"]["minimum"], cfg["hours"]["maximum"]],
        "sha256": sha(artifact), **provenance,
    }
    write_json(directory / "manifest.json", manifest)
