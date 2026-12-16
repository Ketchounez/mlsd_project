import math
import random

from src.common import DAY, write_csv


def generate(cfg, directory):
    rng = random.Random(cfg["seed"])
    orders = []
    events = []
    source = cfg["source"]
    warehouses = cfg["warehouses"]
    step = source["load_refresh_min"] * 60
    total_days = cfg["periods"]["replay"][1]
    params = cfg["hours"]
    current = {}
    for minute in range(-step, total_days * DAY, step):
        day = minute // DAY
        for index, warehouse in enumerate(warehouses):
            hour = minute % DAY / 3600
            load = 0.48 + 0.28 * math.sin((hour - 6) * math.pi / 12)
            load += index * 0.045 + rng.uniform(-0.15, 0.15)
            load = round(max(source["load_ratio"][0], min(source["load_ratio"][1], load)), 4)
            current[warehouse] = load
            events.append({
                "event_id": f"{warehouse}:{minute}", "warehouse_id": warehouse,
                "event_sec": minute, "received_sec": minute + rng.randint(0, source["load_delay_max_min"] * 60),
                "load_ratio": load,
            })
        if day < 0:
            continue
        drift = day >= cfg["replay"]["drift_day"]
        distance_range = cfg["replay"]["drift_distance_km"] if drift else source["distance_km"]
        rain_rate = cfg["replay"]["drift_rain_rate"] if drift else source["rain_rate"]
        for index, offset in enumerate(sorted(rng.sample(range(1, step), cfg["orders_per_day"] * step // DAY))):
            warehouse = rng.choice(warehouses)
            distance = round(rng.uniform(*distance_range), 2)
            rain = rng.random() < rain_rate
            event_sec = minute + offset
            predicted_sec = event_sec + rng.randint(0, 2)
            noise = rng.gauss(0, params["noise_sd"])
            hours = (params["intercept"] + params["distance"] * distance
                     + params["load"] * current[warehouse] + params["rain"] * rain + noise)
            hours = round(max(params["minimum"], min(params["maximum"], hours)), 6)
            delivered = event_sec + math.ceil(hours * 3600)
            orders.append({
                "order_id": f"order-{minute}-{index}", "user_id": f"user-{rng.randrange(5000):04d}",
                "warehouse_id": warehouse, "event_sec": event_sec, "received_sec": predicted_sec,
                "decision_sec": predicted_sec, "prediction_day": predicted_sec // DAY,
                "distance_km": distance, "rain": int(rain),
                "label": hours, "delivered_sec": delivered,
                "label_ready_sec": delivered + rng.randint(0, source["label_ingest_max_min"] * 60),
            })
    write_csv(directory / "orders.csv", orders)
    write_csv(directory / "warehouse_events.csv", events)
    return orders, events
