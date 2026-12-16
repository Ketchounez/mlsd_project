from collections import defaultdict
import csv
import gzip
import hashlib

from src.common import DAY, closed_at
from src.features import Source
from src.monitor import bins, cohort, psi, technical
from src.service import Engine, request_from


def bucket(user_id):
    return int.from_bytes(hashlib.sha256(user_id.encode()).digest()[:8]) % 10000


class ReplaySource(Source):
    def __init__(self, snapshot, incident_day, incident_windows):
        super().__init__(snapshot)
        self.start = incident_day
        self.end = incident_day + incident_windows

    def fetch(self, warehouse, decision_sec, source_schema, timeout_ms):
        day = decision_sec // DAY
        if self.start <= day < self.end and source_schema == "warehouse/basis-points-v2":
            return "0.61"
        return super().fetch(warehouse, decision_sec, source_schema, timeout_ms)


class Rollout:
    def __init__(self, stable, candidate, cfg):
        self.stable = stable
        self.candidate = candidate
        self.cfg = cfg["replay"]
        self.budget = cfg["sla"]["p95_ms"]
        self.phase = "shadow"
        self.bad = 0
        self.good = 0

    def route(self, user_id):
        if self.phase == "promoted" or (
            self.phase == "canary" and bucket(user_id) < 100 * self.cfg["canary_percent"]
        ):
            return self.candidate
        return self.stable

    def advance(self, window, parity, drift):
        n = window["n"]
        if self.phase == "shadow":
            if n >= self.cfg["min_canary_requests"] and window["errors"] == 0 and not window["degraded"] and parity <= 1e-10:
                self.phase = "canary"
                return "start_canary"
            return "hold_shadow"
        if self.phase not in ("canary", "promoted"):
            return ""
        if n < self.cfg["min_canary_requests"]:
            self.bad = self.good = 0
            return "hold_low_volume"
        high_errors = window["errors"] / n > self.cfg["error_limit"]
        slow = window["p95_ms"] > self.budget
        self.bad = self.bad + 1 if high_errors else 0
        self.good = self.good + 1 if not high_errors and not slow and not drift and not window["degraded"] else 0
        if self.bad >= self.cfg["bad_windows_to_rollback"] or slow:
            self.phase = "rolled_back"
            return "rollback_latency" if slow else "rollback_errors"
        if self.phase == "canary" and self.good >= self.cfg["healthy_windows_for_promotion"]:
            self.phase = "promoted"
            return "promote"
        return "wait_error_confirmation" if high_errors else ""


def row_result(order, role, bundle, status, response):
    # Latency in this injected incident is virtual. The HTTP benchmark measures real latency.
    noise_ms = bucket(order["order_id"]) % 1000 / 1000
    hours = response.get("hours")
    low, high = response.get("interval_90_hours", (None, None))
    return {
        "prediction_day": order["prediction_day"], "order_id": order["order_id"],
        "user_id": order["user_id"], "role": role, "model_version": bundle.version,
        "data_schema": bundle.manifest["data_schema"], "http_status": status,
        "degraded_reason": response.get("degraded_reason") or "", "error": response.get("error") or "",
        "latency_ms": 8 + noise_ms, "distance_km": order["distance_km"], "hours": hours,
        "low": low, "high": high, "label": order["label"], "label_ready_sec": order["label_ready_sec"],
    }


def simulate(rows, reference, snapshot, stable, candidate, cfg):
    settings = cfg["replay"]
    source = ReplaySource(snapshot, settings["incident_day"], settings["incident_windows"])
    engine = Engine(source, cfg)
    router = Rollout(stable, candidate, cfg)
    start, end = cfg["periods"]["replay"]
    by_day = defaultdict(list)
    for row in rows:
        if start <= row["prediction_day"] < end:
            by_day[row["prediction_day"]].append(row)
    baseline = bins(reference)
    samples = []
    windows = []
    journal = [{"prediction_day": start, "action": "start_shadow",
                "active": stable.version, "candidate": candidate.version}]
    cohorts = {}
    quality = []
    first_drift = False
    recovery_recorded = False
    try:
        for day in range(start, end):
            phase = router.phase
            current = []
            shadow = []
            parity = 0.0
            for order in by_day[day]:
                payload = request_from(order)
                served = router.route(order["user_id"])
                status, response = engine.predict(served, payload)
                current.append(row_result(order, "served", served, status, response))
                if phase == "shadow":
                    shadow_status, shadow_response = engine.predict(candidate, payload)
                    shadow.append(row_result(order, "shadow", candidate, shadow_status, shadow_response))
                    if status == shadow_status == 200:
                        parity = max(parity, abs(response["hours"] - shadow_response["hours"]))
            samples.extend(current + shadow)
            cohorts[day] = current
            candidate_samples = shadow or [row for row in current if row["model_version"] == candidate.version]
            counts = technical(candidate_samples)
            total = technical(current)
            shift = psi(baseline, bins(current))
            drift = total["n"] >= settings["min_drift_requests"] and shift >= settings["drift_psi"]
            if drift and not first_drift:
                first_drift = True
                journal.append({"prediction_day": day, "action": "investigate_input_shift",
                                "distance_psi": shift, "n": total["n"],
                                "contract_errors": total["errors"], "action_detail": "keep_routes_and_check_data"})
            action = ""
            if phase != "shadow" or day - start + 1 >= settings["shadow_days"]:
                action = router.advance(counts, parity, drift)
            if action:
                journal.append({"prediction_day": day, "action": action, "candidate_n": counts["n"],
                                "candidate_errors": counts["errors"], "candidate_p95_ms_simulated": counts["p95_ms"],
                                "shadow_max_absolute_hours_diff": parity if phase == "shadow" else None,
                                "phase_after_window": router.phase, "stable": router.stable.version})
            if phase == "rolled_back" and not recovery_recorded and not total["errors"] and total["n"]:
                recovery_recorded = True
                journal.append({"prediction_day": day, "action": "confirm_recovery", "n": total["n"],
                                "errors": total["errors"], "active": router.stable.version,
                                "data_schema": router.stable.manifest["data_schema"]})
            windows.append({"prediction_day": day, "phase": phase, **total,
                            "candidate_n": counts["n"], "candidate_errors": counts["errors"],
                            "candidate_degraded": counts["degraded"], "candidate_p95_ms": counts["p95_ms"],
                            "distance_psi": shift, "drift": drift, "action": action})
            for cohort_day, cohort_rows in cohorts.items():
                as_of_day = day + 1
                closes_now = (as_of_day - 1) * DAY < closed_at(cohort_day, cfg) <= as_of_day * DAY
                if cohort_day == day or closes_now:
                    quality.append(cohort(cohort_day, cohort_rows, as_of_day, cfg))
    finally:
        engine.close()
    return windows, journal, quality, samples, router.route("release-audit").version


def save_samples(path, samples):
    with gzip.open(path, "wt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(samples[0]))
        writer.writeheader()
        writer.writerows(samples)
