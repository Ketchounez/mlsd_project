import csv
from concurrent.futures import ThreadPoolExecutor
import gzip
from http.client import HTTPConnection, HTTPException
import json
import os
from pathlib import Path
import platform
import resource
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

from src.common import CONFIG, ROOT, quantile, read_json
from src.features import Source
from src.service import Bundle, Engine, Handler, Server, load_snapshot, request_from


def peak_rss_bytes():
    maximum = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return maximum if sys.platform == "darwin" else maximum * 1024


def model_times(bundle, events):
    rows = []
    for warehouse, records in events.records.items():
        rows.extend({"distance_km": (i * 41) % 1001, "warehouse_load": row["load_ratio"],
                     "rain": i % 2, "warehouse_id": warehouse}
                    for i, row in enumerate(records[:1024]))
    for row in rows:
        bundle.predict(bundle.model, row)
    times = []
    for _ in range(5):
        start = time.perf_counter_ns()
        for row in rows:
            bundle.predict(bundle.model, row)
        times.append({"elapsed_ns": time.perf_counter_ns() - start, "calls": len(rows)})
    return times


def serve_socketpairs(engine, bundle, descriptors):
    context = SimpleNamespace(engine=engine, bundle=bundle, connection_timeout=120)
    channels = [socket.socket(fileno=fd) for fd in descriptors]

    def serve(channel):
        with channel:
            Handler(channel, ("local", 0), context)

    threads = [threading.Thread(target=serve, args=(channel,)) for channel in channels]
    for thread in threads:
        thread.start()
    print("socketpair", flush=True)
    sys.stdin.readline()
    for thread in threads:
        thread.join()


def worker(bundle_path, events_path, descriptors):
    cfg = read_json(CONFIG)
    before = peak_rss_bytes()
    snapshot = load_snapshot(events_path)
    source_peak = peak_rss_bytes()
    bundle = Bundle.load(bundle_path)
    engine = Engine(Source(snapshot), cfg)
    model_peak = peak_rss_bytes()
    timing = model_times(bundle, snapshot)
    try:
        try:
            server = Server(("127.0.0.1", 0), engine, bundle)
        except PermissionError:
            serve_socketpairs(engine, bundle, descriptors)
        else:
            for fd in descriptors:
                os.close(fd)
            with server:
                thread = threading.Thread(target=server.serve_forever)
                thread.start()
                print(server.server_port, flush=True)
                sys.stdin.readline()
                server.shutdown()
                thread.join()
    finally:
        engine.close()
    print(json.dumps({"rss_before_bytes": before, "rss_source_peak_bytes": source_peak,
                      "rss_loaded_peak_bytes": model_peak, "rss_after_peak_bytes": peak_rss_bytes(),
                      "model_raw": timing}), flush=True)


class PairedHTTPConnection(HTTPConnection):
    def __init__(self, channel):
        super().__init__("local", timeout=2)
        self.channel = channel

    def connect(self):
        self.channel.settimeout(self.timeout)
        self.sock = self.channel


class Client:
    def __init__(self, endpoint, workers, channels):
        self.endpoint = endpoint
        self.channels = channels
        self.local = threading.local()
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.connections = []

    def request(self, body, scheduled):
        connection = getattr(self.local, "connection", None)
        if connection is None:
            if self.endpoint == "socketpair":
                connection = PairedHTTPConnection(self.channels.pop())
            else:
                connection = HTTPConnection("127.0.0.1", int(self.endpoint), timeout=2)
            self.local.connection = connection
            self.connections.append(connection)
        start = time.perf_counter()
        status = 0
        degraded = False
        try:
            connection.request("POST", "/predict", body, {"Content-Type": "application/json"})
            response = connection.getresponse()
            data = response.read()
            end = time.perf_counter()
            status = response.status
            degraded = bool(json.loads(data).get("degraded_reason"))
        except (OSError, ValueError, HTTPException):
            end = time.perf_counter()
            connection.close()
        return (round((end - scheduled) * 1000, 5), round((end - start) * 1000, 5), status, int(degraded))

    def warmup(self, bodies, count):
        start = time.perf_counter()
        calls = [self.pool.submit(self.request, bodies[i % len(bodies)], start) for i in range(count)]
        if any(result.result()[2] != 200 for result in calls):
            raise RuntimeError("HTTP warmup failed")

    def round(self, bodies, rate, seconds):
        start = time.perf_counter()
        futures = []
        for index in range(rate * seconds):
            scheduled = start + index / rate
            delay = scheduled - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            futures.append(self.pool.submit(self.request, bodies[index % len(bodies)], scheduled))
        rows = [future.result() for future in futures]
        return rows, time.perf_counter() - start

    def close(self):
        self.pool.shutdown()
        for conn in self.connections:
            conn.close()


def summarize(samples, target, span, budget):
    count = len(samples)
    successful = [sample for sample in samples if sample[2] == 200 and not sample[3]]
    result = {
        "n": count, "target_rps": target, "elapsed_s": round(span, 6),
        "ok": len(successful), "errors": sum(sample[2] != 200 for sample in samples),
        "degraded": sum(sample[3] for sample in samples),
        "p50_ms": quantile([sample[0] for sample in samples], 0.5),
        "p95_ms": quantile([sample[0] for sample in samples], 0.95),
        "http_p50_ms": quantile([sample[1] for sample in samples], 0.5),
        "http_p95_ms": quantile([sample[1] for sample in samples], 0.95),
        "ok_rps": round(len(successful) / span, 3),
    }
    result["stable"] = result["p95_ms"] <= budget and len(successful) == count and result["ok_rps"] >= 0.95 * target
    return result


def measure(bundle_path, events_path, rows, cfg, ramp=False, repeats=None):
    load = cfg["load_test"]
    rate = cfg["sla"]["rps"]
    budgets = cfg["sla"]["p95_ms"]
    bodies = [json.dumps(request_from(row), sort_keys=True).encode() for row in rows[:2048]]
    pairs = [socket.socketpair() for _ in range(load["workers"])]
    descriptors = [remote.fileno() for _, remote in pairs]
    process = subprocess.Popen(
        [sys.executable, "-m", "src.benchmark", "--worker", str(bundle_path), str(events_path),
         *map(str, descriptors)],
        cwd=ROOT, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, pass_fds=descriptors,
    )
    for _, remote in pairs:
        remote.close()
    client = None
    samples = []
    rounds = []
    try:
        endpoint = process.stdout.readline().strip()
        if not endpoint:
            raise RuntimeError("benchmark server did not start")
        client = Client(endpoint, load["workers"], [local for local, _ in pairs])
        client.warmup(bodies, load["warmup"])
        levels = [("sla", rate, load["seconds"])] * (repeats or load["repeats"])
        if ramp:
            levels += [("ramp", speed, load["ramp_seconds"]) for speed in load["ramp_rps"]]
        for index, (phase, target, duration) in enumerate(levels, 1):
            values, elapsed = client.round(bodies, target, duration)
            report = {"phase": phase, "round": index, **summarize(values, target, elapsed, budgets)}
            rounds.append(report)
            samples.extend((bundle_path.name, phase, index, target, seq, *sample)
                           for seq, sample in enumerate(values))
            if phase == "ramp" and not report["stable"]:
                break
    finally:
        if client:
            client.close()
        for local, _ in pairs:
            local.close()
        stdout, _ = process.communicate(input="\n", timeout=10)
    if process.returncode:
        raise RuntimeError(f"benchmark worker exited with code {process.returncode}")
    worker_stats = json.loads(stdout)
    model_raw = worker_stats["model_raw"]
    worker_stats["model_us_per_call_p50"] = quantile(
        [item["elapsed_ns"] / item["calls"] / 1000 for item in model_raw], 0.5)
    sizes = {name: (bundle_path / name).stat().st_size for name in ("model.json", "manifest.json")}
    version_samples = [row[5:] for row in samples if row[1] == "sla"]
    return {
        "artifact_bytes": sizes, "rounds": rounds,
        "transport": "HTTP/1.1 over Unix socket pairs" if endpoint == "socketpair" else "HTTP/1.1 TCP loopback",
        "sla_pooled": summarize(version_samples, rate, sum(item["elapsed_s"] for item in rounds
                                                            if item["phase"] == "sla"), budgets),
        **worker_stats,
    }, samples


def environment():
    model = platform.processor()
    if sys.platform == "darwin":
        query = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True)
        model = query.stdout.strip() or model
    return {"os": platform.platform(), "cpu": model, "logical_cpus": os.cpu_count(),
            "python": platform.python_version(), "server": "one process, 8 feature workers, no numeric thread pool"}


def save_samples(path, samples):
    with gzip.open(path, "wt", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["bundle", "phase", "round", "target_rps", "seq", "from_schedule_ms", "http_ms",
                         "http_status", "degraded"])
        writer.writerows(samples)


if __name__ == "__main__" and sys.argv[1:2] == ["--worker"]:
    worker(Path(sys.argv[2]), Path(sys.argv[3]), list(map(int, sys.argv[4:])))
