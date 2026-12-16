import argparse

from data.generate import generate
from src import benchmark, replay
from src.common import CONFIG, DAY, ROOT, code_version, read_json, sha, write_csv, write_json
from src.evaluate import bootstrap_difference, measurements, predictions, test_slices
from src.features import Snapshot
from src.retrain import check_update
from src.service import Bundle
from src.train import clip, dataset, fit, fit_interval, mature_rows, save_bundle


def write_tables(path, evaluation, performance, journal, update, cfg):
    lines = ["# Результаты прогона", "", "## Разбиение", "",
             "| Выборка | Дни с меткой | Всего строк | Использовано | Исключено до закрытия | Метка не поступила |",
             "|---|---:|---:|---:|---:|---:|"]
    for name, row in evaluation["periods"].items():
        lines.append(f"| {name} | {row['first_used_day']}–{row['last_used_day']} | {row['rows']} | {row['used']} | "
                     f"{row['excluded_until_cohort_closes']} | {row['label_not_arrived']} |")
    lines += ["", "## Лестница моделей", "",
              "| Модель | MAE на валидации, ч | MAE на тесте, ч | Недооценка, доля | Средний недосрок, ч | Покрытие | Ширина, ч |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for name, row in evaluation["test"].items():
        lines.append(f"| {name} | {evaluation['selection_mae_hours'][name]:.4f} | {row['mae_hours']:.4f} | "
                     f"{row['underestimate_share']:.2%} | {row['mean_shortfall_hours']:.3f} | "
                     f"{row['interval_coverage']:.2%} | {row['interval_width_hours']:.3f} |")
    ci = evaluation["mae_gain_ci95_hours"]
    lines += ["", f"Выбрана {evaluation['selected']}. Разность MAE (медиана минус выбранная модель) "
                   f"с 95% ДИ от {ci['low']:.3f} до {ci['high']:.3f} ч по {ci['blocks']} дневным блокам.",
              "", "## Срезы теста", "",
              "| Срез | Заказов | MAE медианы, ч | MAE модели, ч | Средний недосрок модели, ч | Покрытие модели |",
              "|---|---:|---:|---:|---:|---:|"]
    for name, row in evaluation["slices"].items():
        m = row["selected"]
        lines.append(f"| {name} | {m['n']} | {row['median']['mae_hours']:.3f} | {m['mae_hours']:.3f} | "
                     f"{m['mean_shortfall_hours']:.3f} | {m['interval_coverage']:.2%} |")
    lines += ["", f"## HTTP при {cfg['sla']['rps']} запросах/с", "",
              "| Версия | Запросов | Ошибок | Деградаций | p50, мс | p95, мс | Модель, мкс/вызов | Модель + манифест, байт | Peak RSS, МиБ |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name, row in performance["versions"].items():
        h = row["sla_pooled"]
        lines.append(f"| {name} | {h['n']} | {h['errors']} | {h['degraded']} | {h['p50_ms']:.3f} | {h['p95_ms']:.3f} | "
                     f"{row['model_us_per_call_p50']:.3f} | {sum(row['artifact_bytes'].values())} | "
                     f"{row['rss_after_peak_bytes'] / 2**20:.2f} |")
    lines += ["", "| Версия | Целевой RPS | Успешный RPS | p95, мс | Ошибки | Деградации | Устойчиво |",
              "|---|---:|---:|---:|---:|---:|---|"]
    for version, measured in performance["versions"].items():
        for row in measured["rounds"]:
            if row["phase"] == "ramp":
                lines.append(f"| {version} | {row['target_rps']} | {row['ok_rps']} | {row['p95_ms']:.3f} | "
                             f"{row['errors']} | {row['degraded']} | {'да' if row['stable'] else 'нет'} |")
    lines += ["", "## Воспроизведение выпуска", "",
              "| День | Событие | Наблюдений | Ошибок |",
              "|---|---|---:|---:|"]
    for entry in journal:
        n = entry.get("candidate_n", entry.get("n", "—"))
        errors = entry.get("candidate_errors", entry.get("errors", entry.get("contract_errors", "—")))
        lines.append(f"| {entry['prediction_day']} | {entry['action']} | {n} | {errors} |")
    lines += ["", "## Переобучение", "",
              "| Версия | Заказов | MAE, ч | Средний недосрок, ч | Покрытие | Ширина, ч |",
              "|---|---:|---:|---:|---:|---:|"]
    for name in ("active", "proposed"):
        r = update[name]
        lines.append(f"| {name} | {r['n']} | {r['mae_hours']:.4f} | {r['mean_shortfall_hours']:.3f} | "
                     f"{r['interval_coverage']:.2%} | {r['interval_width_hours']:.3f} |")
    lines += ["", f"Решение проверки — {update['decision']}. Версия после локального допуска — "
                   f"{update['active_after_local_gate']}.", ""]
    path.write_text("\n".join(lines))


def run_replay(rows, train, snapshot, stable, candidate, cfg, reports):
    windows, journal, quality, requests, active = replay.simulate(rows, train, snapshot, stable, candidate, cfg)
    write_csv(reports / "replay_windows.csv", windows)
    write_csv(reports / "cohorts.csv", quality)
    write_json(reports / "replay_journal.json", journal)
    replay.save_samples(reports / "replay_requests.csv.gz", requests)
    return journal, active


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay-only", action="store_true", help="reproduce the incident using saved bundles")
    args = parser.parse_args()
    cfg = read_json(CONFIG)
    reports = ROOT / "reports"
    artifacts = ROOT / "artifacts"
    generated = ROOT / "data/generated"
    events_path = generated / "warehouse_events.csv"
    print("Генерация данных" if args.replay_only else "Генерация и обучение", flush=True)
    orders, events = generate(cfg, generated)
    snapshot = Snapshot(events)
    rows = dataset(orders, snapshot)
    bounds = [cfg["hours"]["minimum"], cfg["hours"]["maximum"]]
    frames, audit = {}, {}
    for name in ("train", "selection", "calibration", "test"):
        period = cfg["periods"][name]
        frames[name], audit[name] = mature_rows(rows, period, period[1] * DAY, cfg)
    train, selection, calibration, test = (frames[name] for name in ("train", "selection", "calibration", "test"))
    if args.replay_only:
        stable = Bundle.load(artifacts / "v1")
        candidate = Bundle.load(artifacts / "v2")
        actual_data = {file: sha(generated / file) for file in ("orders.csv", "warehouse_events.csv")}
        for bundle in (stable, candidate):
            if bundle.manifest["data_sha256"] != actual_data or bundle.manifest["config_sha256"] != sha(CONFIG):
                raise ValueError(f"{bundle.version} needs a full run for this configuration")
        run_replay(rows, train, snapshot, stable, candidate, cfg, reports)
        print("Готово. reports/replay_journal.json", flush=True)
        return
    models = {kind: fit(train, kind) for kind in ("median", "linear", "spline")}
    selection_scores = {
        kind: measurements(selection, predictions(model, selection, bounds), 0, bounds)["mae_hours"]
        for kind, model in models.items()
    }
    selected = "median"
    for challenger in ("linear", "spline"):
        if selection_scores[selected] - selection_scores[challenger] >= cfg["minimum_mae_gain_hours"]:
            selected = challenger
    radii = {kind: fit_interval(model, calibration, cfg) for kind, model in models.items()}
    test_predictions = {kind: predictions(model, test, bounds) for kind, model in models.items()}
    evaluation = {
        "selected": selected, "selection_mae_hours": selection_scores, "periods": audit,
        "interval_radius_hours": radii,
        "test": {kind: measurements(test, point, radii[kind], bounds) for kind, point in test_predictions.items()},
        "mae_gain_ci95_hours": bootstrap_difference(test, test_predictions["median"], test_predictions[selected], cfg),
        "slices": test_slices(test, test_predictions["median"], test_predictions[selected],
                              radii["median"], radii[selected], bounds, cfg),
    }
    provenance = {
        "seed": cfg["seed"], "code_sha256": code_version(), "config_sha256": sha(CONFIG),
        "data_sha256": {file: sha(generated / file) for file in ("orders.csv", "warehouse_events.csv")},
    }
    write_json(reports / "provenance.json", {**provenance, "orders": len(rows), "warehouse_events": len(events)})
    write_json(reports / "offline.json", evaluation)
    for version, runtime in (("v1", "generic"), ("v2", "compiled")):
        save_bundle(artifacts / version, version, runtime, models[selected], radii[selected], cfg,
                    {**provenance, "fit_periods": {name: audit[name] for name in ("train", "selection", "calibration")}})
    stable = Bundle.load(artifacts / "v1")
    candidate = Bundle.load(artifacts / "v2")
    compiled = [clip(candidate.predict(candidate.model, row), bounds) for row in test]
    matched = measurements(test, compiled, radii[selected], bounds)
    performance = {
        "environment": benchmark.environment(), "load_config": cfg["load_test"], "versions": {},
        "quality": {"v1": evaluation["test"][selected], "v2": matched,
                    "max_absolute_prediction_diff_hours": max(abs(a - b) for a, b
                    in zip(test_predictions[selected], compiled, strict=True))},
    }
    print("Стенд HTTP и замер двух версий", flush=True)
    raw = []
    for version in ("v1", "v2"):
        result, samples = benchmark.measure(artifacts / version, events_path, test, cfg, ramp=True)
        performance["versions"][version] = result
        raw.extend(samples)
    write_json(reports / "performance.json", performance)
    print("Тень, канарейка, мониторинг и откат", flush=True)
    journal, active = run_replay(rows, train, snapshot, stable, candidate, cfg, reports)
    print("Переобучение и повторная проверка SLA", flush=True)
    update, update_samples = check_update(rows, {"v1": stable, "v2": candidate}[active], artifacts,
                                          events_path, cfg, provenance)
    raw.extend(update_samples)
    benchmark.save_samples(reports / "http_samples.csv.gz", raw)
    write_json(reports / "update.json", update)
    write_tables(reports / "results.md", evaluation, performance, journal, update, cfg)
    print("Готово. reports/results.md", flush=True)


if __name__ == "__main__":
    main()
