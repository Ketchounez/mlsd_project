from bisect import bisect_right
from collections import defaultdict
from statistics import median

from src.common import FIELDS


class FeatureError(ValueError):
    pass


class Snapshot:
    def __init__(self, events):
        grouped = defaultdict(list)
        for event in events:
            grouped[event["warehouse_id"]].append(event)
        self.records = {
            warehouse: sorted(records, key=lambda row: (row["event_sec"], row["received_sec"]))
            for warehouse, records in grouped.items()
        }
        self.event_times = {
            warehouse: [event["event_sec"] for event in records]
            for warehouse, records in self.records.items()
        }

    def lookup(self, warehouse, decision_sec):
        records = self.records.get(warehouse, ())
        end = bisect_right(self.event_times.get(warehouse, ()), decision_sec)
        for index in range(end - 1, -1, -1):
            if records[index]["received_sec"] <= decision_sec:
                return records[index]["load_ratio"]
        return None


def normalize_load(raw, source_schema):
    if raw is None:
        return None
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise FeatureError("invalid_load_type")
    if source_schema == "warehouse/ratio-v1" and 0 <= raw <= 1:
        return raw
    if source_schema == "warehouse/basis-points-v2" and isinstance(raw, int) and 0 <= raw <= 10000:
        return raw / 10000
    raise FeatureError("invalid_load_contract")


class Source:
    def __init__(self, snapshot):
        self.snapshot = snapshot

    def fetch(self, warehouse, decision_sec, source_schema, timeout_ms):
        load = self.snapshot.lookup(warehouse, decision_sec)
        if load is None or source_schema == "warehouse/ratio-v1":
            return load
        if source_schema == "warehouse/basis-points-v2":
            return round(load * 10000)
        raise FeatureError("unknown_source_schema")


def assemble(order, load):
    return {"distance_km": order["distance_km"], "warehouse_load": load, "rain": int(order["rain"])}


def fit_fill(rows):
    return median(row["warehouse_load"] for row in rows if row["warehouse_load"] is not None)


def values(row, fill):
    return {field: fill if field == "warehouse_load" and row[field] is None else row[field]
            for field in FIELDS}
