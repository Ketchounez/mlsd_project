from http.client import HTTPConnection
import json
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace
import unittest

from src.common import CONFIG, DAY, closed_at, read_json
from src.features import Snapshot, Source
from src.monitor import cohort, psi
from src.replay import ReplaySource, Rollout, bucket
from src.service import Bundle, Engine, Handler
from src.train import compile_model, compiled_predict, generic_predict, mature_rows, save_bundle


def reading(event_sec, received_sec, load):
    return {"warehouse_id": "north", "event_sec": event_sec,
            "received_sec": received_sec, "load_ratio": load}


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.cfg = read_json(CONFIG)
        self.snapshot = Snapshot([reading(0, 0, 0.5)])
        self.payload = {"order_id": "test", "warehouse_id": "north", "decision_sec": 12,
                        "distance_km": 100, "rain": False}
        self.model = {"kind": "linear", "fill": 0.4, "bias": 12, "terms": [
            {"field": key, "knot": None, "mean": 0, "scale": 1, "weight": weight}
            for key, weight in [("distance_km", 0.04), ("warehouse_load", 18), ("rain", 6)]
        ]}
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        for version, runtime in (("v1", "generic"), ("v2", "compiled")):
            save_bundle(self.path / version, version, runtime, self.model, 5, self.cfg, {})
        self.stable = Bundle.load(self.path / "v1")
        self.candidate = Bundle.load(self.path / "v2")

    def engine(self, source=None):
        engine = Engine(source or Source(self.snapshot), self.cfg)
        self.addCleanup(engine.close)
        return engine

    def test_event_and_arrival_times_filter_independently(self):
        snapshot = Snapshot([reading(0, 0, 0.5), reading(10, 20, 0.8), reading(15, 5, 0.9)])
        self.assertEqual(snapshot.lookup("north", 12), 0.5)
        self.assertEqual(snapshot.lookup("north", 15), 0.9)
        self.assertEqual(Snapshot([reading(10, 20, 0.8)]).lookup("north", 20), 0.8)

    def test_late_event_does_not_change_historical_prediction(self):
        first = self.engine()
        snapshot = Snapshot([reading(0, 0, 0.5), reading(10, 13, 0.9)])
        with_late = self.engine(Source(snapshot))
        result = first.predict(self.stable, self.payload)
        self.assertEqual(result, with_late.predict(self.stable, self.payload))
        self.assertEqual(result[1]["hours"], 25)
        self.assertAlmostEqual(with_late.predict(self.stable, dict(self.payload, decision_sec=13))[1]["hours"], 32.2)

    def test_maturity_checks_the_label_and_cohort_boundary(self):
        end = closed_at(1, self.cfg)
        known = {"prediction_day": 1, "label_ready_sec": end, "warehouse_load": 0.5}
        future = dict(known, label_ready_sec=end + 1)
        recently_delivered = dict(known, prediction_day=2)
        closed, audit = mature_rows([known, future, recently_delivered], (1, 3), end, self.cfg)
        self.assertEqual(closed, [known])
        self.assertEqual(audit["label_not_arrived"], 1)
        self.assertEqual(audit["excluded_until_cohort_closes"], 2)

    def test_cohort_masks_even_ready_labels_until_window_closes(self):
        label_at = 3600
        base = {"label": 25, "label_ready_sec": label_at, "hours": 24, "low": 19, "high": 29}
        failed = dict(base, label_ready_sec=2 * DAY, hours=None)
        samples = [base, failed]
        partial = cohort(0, samples, 1, self.cfg)
        self.assertEqual(partial["ready_fraction"], 0.5)
        self.assertIsNone(partial["mae_hours"])
        covered = cohort(0, samples, 8, self.cfg)
        self.assertEqual(covered["ready_fraction"], 1)
        self.assertIsNone(covered["mae_hours"])
        final = cohort(0, samples, 9, self.cfg)
        self.assertEqual(final["n_scored"], 1)
        self.assertEqual(final["mae_hours"], 1)
        self.assertEqual(final["interval_coverage"], 1)

    def test_input_validation_and_feature_order(self):
        engine = self.engine()
        expected = engine.predict(self.stable, self.payload)
        reordered = dict(reversed(list(self.payload.items())))
        self.assertEqual(engine.predict(self.stable, reordered), expected)
        cases = [
            (dict(self.payload, warehouse_id="moon"), "unknown_warehouse"),
            ({k: v for k, v in self.payload.items() if k != "rain"}, "invalid_fields"),
            (dict(self.payload, distance_km=float("nan")), "invalid_distance"),
            (dict(self.payload, label=25), "invalid_fields"),
            (dict(self.payload, rain=1), "invalid_rain"),
        ]
        for payload, reason in cases:
            with self.subTest(reason=reason):
                status, error = engine.predict(self.stable, payload)
                self.assertEqual(status, 422)
                self.assertEqual(error["error"], reason)

    def test_missing_and_timeout_return_predefined_degraded_prediction(self):
        release = threading.Event()

        class SlowSource:
            def fetch(self, warehouse, decision_sec, source_schema, timeout_ms):
                release.wait()
                return 0.9

        try:
            status, result = self.engine(SlowSource()).predict(self.stable, self.payload)
            self.assertEqual(status, 200)
            self.assertEqual(result["degraded_reason"], "warehouse_timeout")
            self.assertAlmostEqual(result["hours"], 23.2)
        finally:
            release.set()
        status, missing = self.engine(Source(Snapshot([]))).predict(self.stable, self.payload)
        self.assertEqual(status, 200)
        self.assertEqual(missing["degraded_reason"], "warehouse_missing")
        self.assertEqual(result["hours"], missing["hours"])

    def test_offline_online_and_compiled_match(self):
        engine = self.engine()
        row = {"distance_km": 100, "warehouse_load": 0.5, "rain": 0}
        expected = generic_predict(self.model, row)
        for version in (self.stable, self.candidate):
            status, result = engine.predict(version, self.payload)
            self.assertEqual(status, 200)
            self.assertEqual(result["model_version"], version.version)
            self.assertAlmostEqual(result["hours"], expected)
            self.assertEqual(result["interval_90_hours"], [20, 30])
        spline = dict(self.model, terms=self.model["terms"] + [
            {"field": "distance_km", "knot": 50, "mean": 3, "scale": 20, "weight": -5}
        ])
        for distance in (0, 50, 100):
            row["distance_km"] = distance
            self.assertAlmostEqual(compiled_predict(compile_model(spline), row), generic_predict(spline, row))

    def test_bundle_rejects_mixed_model_or_feature_schema(self):
        target = self.path / "v2/model.json"
        target.write_text((self.path / "v1/model.json").read_text())
        with self.assertRaisesRegex(ValueError, "incompatible bundle"):
            Bundle.load(self.path / "v2")
        manifest = self.path / "v1/manifest.json"
        bad = read_json(manifest)
        bad["data_schema"] = "warehouse/basis-points-v2"
        manifest.write_text(json.dumps(bad))
        with self.assertRaisesRegex(ValueError, "incompatible bundle"):
            Bundle.load(self.path / "v1")

    def test_canary_is_sticky_and_rolls_back_to_compatible_features(self):
        rollout = Rollout(self.stable, self.candidate, self.cfg)
        config = self.cfg["replay"]
        minimum = config["min_canary_requests"]
        uid = next(str(i) for i in range(1000) if bucket(str(i)) < 100 * config["canary_percent"])
        self.assertIs(rollout.route(uid), self.stable)
        healthy = {"n": minimum, "errors": 0, "degraded": 0, "p95_ms": 8}
        self.assertEqual(rollout.advance(healthy, 0.0, False), "start_canary")
        self.assertTrue(all(rollout.route(uid) is self.candidate for _ in range(3)))
        source = ReplaySource(self.snapshot, config["incident_day"], config["incident_windows"])
        engine = self.engine(source)
        payload = dict(self.payload, decision_sec=config["incident_day"] * DAY)
        status, failure = engine.predict(rollout.route(uid), payload)
        self.assertEqual(status, 503)
        self.assertEqual(failure["error"], "invalid_load_type")
        bad = dict(healthy, errors=minimum)
        self.assertEqual(rollout.advance(bad, 0, False), "wait_error_confirmation")
        self.assertEqual(rollout.advance(dict(bad, n=minimum - 1), 0, False), "hold_low_volume")
        self.assertEqual(rollout.advance(bad, 0, False), "wait_error_confirmation")
        self.assertEqual(rollout.advance(bad, 0, False), "rollback_errors")
        status, result = engine.predict(rollout.route(uid), payload)
        self.assertEqual(status, 200)
        self.assertEqual(result["model_version"], "v1")
        self.assertEqual(rollout.route(uid).manifest["data_schema"], "warehouse/ratio-v1")
        self.assertEqual(result["hours"], 25)

    def test_latency_rule_does_not_wait_for_errors(self):
        rollout = Rollout(self.stable, self.candidate, self.cfg)
        healthy = {"n": 300, "errors": 0, "degraded": 0, "p95_ms": 8}
        rollout.advance(healthy, 0, False)
        self.assertEqual(rollout.advance(dict(healthy, p95_ms=101), 0, False), "rollback_latency")

    def test_drift_calculation(self):
        original = [0, 1, 2, 3, 4] * 100
        self.assertEqual(psi(original, original), 0)
        self.assertGreater(psi(original, [4] * 500), self.cfg["replay"]["drift_psi"])

    def test_http_request_and_json_response_use_the_same_engine(self):
        incoming, outgoing = socket.socketpair()
        self.addCleanup(incoming.close)
        self.addCleanup(outgoing.close)
        context = SimpleNamespace(engine=self.engine(), bundle=self.candidate)
        worker = threading.Thread(target=Handler, args=(outgoing, ("local", 0), context), daemon=True)
        worker.start()
        connection = HTTPConnection("local", timeout=1)
        incoming.settimeout(1)
        connection.sock = incoming
        try:
            connection.request("POST", "/predict", json.dumps(self.payload), {"Connection": "close"})
            response = connection.getresponse()
            self.assertEqual(response.status, 200)
            self.assertEqual(json.loads(response.read())["hours"], 25)
        finally:
            connection.close()
        worker.join(timeout=1)
        self.assertFalse(worker.is_alive())


if __name__ == "__main__":
    unittest.main()
