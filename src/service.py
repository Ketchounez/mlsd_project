import argparse
from concurrent.futures import ThreadPoolExecutor, TimeoutError
import csv
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path
import socket
from threading import BoundedSemaphore

from src.common import CONFIG, FIELDS, ROOT, read_json, sha
from src.features import FeatureError, Snapshot, Source, assemble, normalize_load
from src.train import clip, compiled_predict, generic_predict

REQUEST_FIELDS = {"order_id", "warehouse_id", "decision_sec", "distance_km", "rain"}
RUNTIMES = {
    "generic": ("warehouse/ratio-v1", generic_predict),
    "compiled": ("warehouse/basis-points-v2", compiled_predict),
}


def request_from(order):
    return {**{field: order[field] for field in REQUEST_FIELDS}, "rain": bool(order["rain"])}


def validate(payload, warehouses):
    if not isinstance(payload, dict) or set(payload) != REQUEST_FIELDS:
        raise ValueError("invalid_fields")
    if not isinstance(payload["order_id"], str) or not 1 <= len(payload["order_id"]) <= 100:
        raise ValueError("invalid_order_id")
    if payload["warehouse_id"] not in warehouses:
        raise ValueError("unknown_warehouse")
    if type(payload["decision_sec"]) is not int or payload["decision_sec"] < 0:
        raise ValueError("invalid_decision_time")
    distance = payload["distance_km"]
    if type(distance) not in (int, float) or not 0 <= distance <= 1000 or not math.isfinite(distance):
        raise ValueError("invalid_distance")
    if type(payload["rain"]) is not bool:
        raise ValueError("invalid_rain")


@dataclass(frozen=True)
class Bundle:
    manifest: dict
    model: dict
    predict: object

    @classmethod
    def load(cls, directory):
        artifact = directory / "model.json"
        manifest = read_json(directory / "manifest.json")
        source_schema, predict = RUNTIMES[manifest["runtime"]]
        if (manifest["sha256"] != sha(artifact) or manifest["data_schema"] != source_schema
                or manifest["model_schema"] != "delivery/1" or manifest["input_schema"] != "order/1"
                or manifest["feature_order"] != list(FIELDS)):
            raise ValueError("incompatible bundle")
        return cls(manifest, read_json(artifact), predict)

    @property
    def version(self):
        return self.manifest["version"]


class Engine:
    def __init__(self, source, cfg):
        self.source = source
        self.warehouses = tuple(cfg["warehouses"])
        self.timeout_ms = cfg["source"]["prediction_features_wait_ms"]
        self.pool = ThreadPoolExecutor(max_workers=8)
        self.slots = BoundedSemaphore(32)

    def close(self):
        self.pool.shutdown(wait=True, cancel_futures=True)

    def features(self, payload, data_schema):
        if not self.slots.acquire(blocking=False):
            return None, "warehouse_overloaded"
        future = self.pool.submit(
            self.source.fetch, payload["warehouse_id"], payload["decision_sec"], data_schema, self.timeout_ms
        )
        future.add_done_callback(lambda _: self.slots.release())
        try:
            raw = future.result(timeout=self.timeout_ms / 1000)
        except TimeoutError:
            future.cancel()
            return None, "warehouse_timeout"
        except OSError:
            return None, "warehouse_unavailable"
        load = normalize_load(raw, data_schema)
        return load, "warehouse_missing" if load is None else None

    def predict(self, bundle, payload):
        manifest = bundle.manifest
        try:
            validate(payload, self.warehouses)
        except ValueError as error:
            return 422, {"error": str(error), "model_version": bundle.version}
        try:
            load, reason = self.features(payload, manifest["data_schema"])
        except FeatureError as error:
            return 503, {"error": str(error), "model_version": bundle.version}
        row = assemble(payload, load)
        bounds = manifest["bounds"]
        hours = clip(bundle.predict(bundle.model, row), bounds)
        radius = manifest["interval_radius"]
        return 200, {
            "order_id": payload["order_id"], "model_version": bundle.version,
            "hours": hours, "interval_90_hours": [clip(hours - radius, bounds), clip(hours + radius, bounds)],
            "degraded_reason": reason,
        }


def load_snapshot(path):
    with path.open(newline="") as stream:
        return Snapshot([
            dict(row, event_sec=int(row["event_sec"]), received_sec=int(row["received_sec"]),
                 load_ratio=float(row["load_ratio"]))
            for row in csv.DictReader(stream)
        ])


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        super().setup()
        if self.connection.family in (socket.AF_INET, socket.AF_INET6):
            self.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.connection.settimeout(getattr(self.server, "connection_timeout", 30))

    def log_message(self, format, *args):
        return

    def reply(self, status, response):
        body = json.dumps(response, separators=(",", ":"), allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self.reply(200, {"ok": True, "model_version": self.server.bundle.version})
        else:
            self.reply(404, {"error": "unknown_route"})

    def do_POST(self):
        if self.path != "/predict":
            self.close_connection = True
            return self.reply(404, {"error": "unknown_route"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            size = 0
        if not 0 < size <= 4096:
            self.close_connection = True
            return self.reply(400, {"error": "invalid_body_size"})
        try:
            payload = json.loads(self.rfile.read(size))
        except (ValueError, RecursionError):
            return self.reply(400, {"error": "invalid_json"})
        self.reply(*self.server.engine.predict(self.server.bundle, payload))


class Server(ThreadingHTTPServer):
    request_queue_size = 128

    def __init__(self, address, engine, bundle):
        self.engine = engine
        self.bundle = bundle
        super().__init__(address, Handler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=ROOT / "artifacts/v1")
    parser.add_argument("--events", type=Path, default=ROOT / "data/generated/warehouse_events.csv")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    engine = Engine(Source(load_snapshot(args.events)), read_json(CONFIG))
    bundle = Bundle.load(args.bundle)
    try:
        with Server((args.host, args.port), engine, bundle) as server:
            print(f"http://{args.host}:{server.server_port} ({bundle.version})", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        engine.close()


if __name__ == "__main__":
    main()
