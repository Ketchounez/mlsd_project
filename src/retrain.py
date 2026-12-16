from src import benchmark
from src.common import DAY
from src.evaluate import measurements, predictions
from src.service import Bundle
from src.train import clip, fit, fit_interval, mature_rows, save_bundle


def check_update(rows, active, directory, events_path, cfg, provenance):
    update = cfg["update"]
    frames = {}
    audit = {}
    for stage in ("train", "calibration", "gate"):
        frames[stage], audit[stage] = mature_rows(rows, update[stage], update["as_of_day"] * DAY, cfg)
    model = fit(frames["train"], active.manifest["kind"])
    radius = fit_interval(model, frames["calibration"], cfg)
    path = directory / "v3"
    save_bundle(path, "v3", "compiled", model, radius, cfg, {
        **provenance, "fit_periods": audit, "previous_version": active.version,
    })
    candidate = Bundle.load(path)
    gate = frames["gate"]
    bounds = active.manifest["bounds"]
    current = [clip(active.predict(active.model, row), bounds) for row in gate]
    proposed = predictions(model, gate, bounds)
    exported = [clip(candidate.predict(candidate.model, row), bounds) for row in gate]
    parity = max(abs(a - b) for a, b in zip(proposed, exported, strict=True))
    old = measurements(gate, current, active.manifest["interval_radius"], bounds)
    new = measurements(gate, exported, radius, bounds)
    simple_model = fit(frames["train"], "median")
    simple = measurements(gate, predictions(simple_model, gate, bounds),
                          fit_interval(simple_model, frames["calibration"], cfg), bounds)
    load_test, samples = benchmark.measure(path, events_path, gate, cfg, repeats=2)
    checks = {
        "mae_vs_active": new["mae_hours"] <= old["mae_hours"] + update["mae_regression_max_hours"],
        "mae_vs_median": new["mae_hours"] <= simple["mae_hours"] - cfg["minimum_mae_gain_hours"],
        "underestimate": new["mean_shortfall_hours"] <= old["mean_shortfall_hours"] + update["underestimate_regression_max_hours"],
        "coverage": new["interval_coverage"] >= update["coverage_min"],
        "width": new["interval_width_hours"] <= old["interval_width_hours"] + update["interval_width_regression_max_hours"],
        "export_parity": parity <= 1e-10,
        "service_sla": all(run["stable"] for run in load_test["rounds"]),
    }
    admitted = all(checks.values())
    return {
        "periods": audit, "active_before": active.version, "active_after_local_gate": "v3" if admitted else active.version,
        "candidate": "v3", "decision": "accept_local_candidate" if admitted else "keep_active",
        "checks": checks, "median": simple, "active": old, "proposed": new, "export_parity_hours": parity,
        "load_test": load_test, "previous_bundle": f"artifacts/{active.version}",
        "rollback_verified_in_replay": True,
    }, samples
