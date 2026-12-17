#!/usr/bin/env python
"""Backfill MLflow Tracing from EpisodeTrace JSON files already on disk.

Проектные прогоны пишут трейсы эпизодов в runs/<run_id>/traces/<task_id>/<mode>.json
(src/lr4/trace.py) и логировали их в MLflow только как артефакты-файлы. Этот скрипт
пересоздаёт их как полноценные трейсы MLflow Tracing (дерево спанов) и привязывает
к УЖЕ существующим MLflow-ранам в эксперименте (сопоставление по имени рана =
имя каталога прогона). Ничего не перезапускается: читаются только готовые JSON.

Маппинг событий EpisodeTrace -> спаны:
    model_call            -> LLM span (промпты, ответ, tool_calls, токены)
    model_call_error      -> LLM span, статус ERROR
    model_call_rejected   -> LLM span, статус ERROR (context limit)
    tool_call             -> TOOL span (аргументы, результат, ошибка)
    plan_validated        -> CHAIN span (валидированный план)
    plan_invalid / plan_model_error / plan_step_rejected / agent_error
                          -> CHAIN span, статус ERROR
    tool_calls_stopped_at_limit и прочие
                          -> UNKNOWN span
    episode_start/end, trace_start/resume
                          -> не спаны, а атрибуты root-спана эпизода

Ограничение публичного tracing API: исторические таймстемпы для спанов задать
нельзя, поэтому у бэкфилл-трейсов время начала = момент выполнения скрипта.
Содержимое (сообщения, ответы, токены, длительности из событий) сохраняется
полностью; длительности episode/model/tool берутся из полей duration_s.

Использование (из корня проекта, в окружении с mlflow):
    python utils/backfill_mlflow_traces.py                      # все прогоны в runs/
    python utils/backfill_mlflow_traces.py --run-dir runs/holdout_20261216T123121_24a8fa5a
    python utils/backfill_mlflow_traces.py --limit 1            # smoke test: 1 эпизод
    python utils/backfill_mlflow_traces.py --dry-run            # только посчитать, без записи

Бэкфилл идемпотентен по сути: повторный запуск добавит дубли трейсов (старые
можно удалить в UI или через MlflowClient.delete_traces), данные ранов и
артефакты не меняются.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Сколько раз повторять эпизод при временной блокировке sqlite (database is locked).
LOCK_RETRY_ATTEMPTS = 4
LOCK_RETRY_BASE_SLEEP_S = 1.0

ROOT_SPAN_SKIP = {"episode_trace_start", "episode_trace_resume", "episode_start", "episode_end"}
ERROR_EVENT_TYPES = {
    "model_call_error", "model_call_rejected", "plan_invalid",
    "plan_model_error", "plan_step_rejected", "agent_error",
}


def load_config(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def sqlite_path_from_uri(uri: str) -> str | None:
    if uri.startswith("sqlite:////"):
        return uri[len("sqlite:////"):]
    if uri.startswith("sqlite:///"):
        return uri[len("sqlite:///"):]
    return None


def existing_traces_by_run(db_path: str | None, experiment_id: str) -> dict[str, set[str]]:
    """run_id -> имена трейсов, уже записанных в целевой эксперимент (идемпотентность).

    Ключ дедупликации — пара (sourceRun, trace_name): episode_id НЕ уникален
    между прогонами (все dev-прогоны исполняют одни и те же задачи), поэтому
    глобальный набор имён ошибочно считал бы трейсы разных прогонов дублями.

    Чтение только через read-only sqlite; при любой ошибке возвращает пустой
    словарь, чтобы бэкфилл просто продолжился без дедупликации.
    """
    if not db_path or not Path(db_path).exists():
        return {}
    import sqlite3
    try:
        con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=30)
        try:
            rows = con.execute(
                "select i.trace_name, m.value "
                "from trace_info i "
                "left join trace_request_metadata m "
                "  on m.request_id = i.request_id and m.key = 'mlflow.sourceRun' "
                "where i.experiment_id = ?",
                (str(experiment_id),),
            ).fetchall()
            out: dict[str, set[str]] = {}
            for name, run_id in rows:
                if not name:
                    continue
                out.setdefault(run_id or "", set()).add(name)
            return out
        finally:
            con.close()
    except Exception as e:
        print(f"warning: dedup pre-check failed ({e}); continuing without it", file=sys.stderr)
        return {}


def resolve_tracking_uri(uri: str) -> str:
    # sqlite:///mlflow.db — относительный путь; якорим к корню проекта,
    # чтобы скрипт работал из любого каталога.
    if uri.startswith("sqlite:///") and not uri.startswith("sqlite:////"):
        rel = uri[len("sqlite:///"):]
        if not Path(rel).is_absolute():
            return "sqlite:///" + str((PROJECT_ROOT / rel).resolve())
    return uri


def find_mlflow_runs(client, experiment_id: str) -> dict[str, str]:
    """run_name -> run_id для всех ранов эксперимента."""
    mapping: dict[str, str] = {}
    for run in client.search_runs(experiment_ids=[experiment_id], max_results=1000):
        name = run.data.tags.get("mlflow.runName") or run.info.run_id
        mapping[name] = run.info.run_id
    return mapping


def _json_safe(value):
    try:
        json.dumps(value)
        return value
    except Exception:
        return str(value)


def log_event_span(event: dict):
    """Создаёт спан для одного события трейса внутри текущего контекста."""
    import mlflow
    from mlflow.entities import SpanType

    etype = event.get("type", "unknown")
    status = "ERROR" if etype in ERROR_EVENT_TYPES else "OK"

    if etype == "model_call":
        name = f"model_call ({event.get('kind', '?')})"
        span_type = SpanType.LLM
        inputs = {
            "messages": event.get("input_messages"),
            "tool_names": event.get("tool_names"),
            "message_count": event.get("message_count"),
        }
        outputs = {
            "response_text": event.get("response_text"),
            "tool_calls": event.get("tool_calls"),
            "finish_reason": event.get("finish_reason"),
        }
        attributes = {
            "input_tokens": event.get("input_tokens"),
            "output_tokens": event.get("output_tokens"),
            "estimated_input_tokens": event.get("estimated_input_tokens"),
            "token_counter": event.get("token_counter"),
            "duration_s": event.get("duration_s"),
        }
    elif etype in ("model_call_error", "model_call_rejected"):
        name = f"{etype} ({event.get('kind', '?')})"
        span_type = SpanType.LLM
        inputs = {"messages": event.get("input_messages")}
        outputs = {k: event.get(k) for k in ("error", "reason", "message_count") if k in event}
        attributes = {"duration_s": event.get("duration_s")}
    elif etype == "tool_call":
        name = f"tool_call: {event.get('tool', '?')}"
        span_type = SpanType.TOOL
        error = event.get("error")
        if error:
            status = "ERROR"
        inputs = {"arguments": event.get("arguments"), "arguments_raw": event.get("arguments_raw")}
        outputs = {"result": event.get("result"), "error": error, "executed": event.get("executed")}
        attributes = {"duration_s": event.get("duration_s")}
    elif etype == "plan_validated":
        name = "plan_validated"
        span_type = SpanType.CHAIN
        inputs = {"raw_plan": event.get("raw_plan")}
        outputs = {"steps": event.get("steps")}
        attributes = {}
    elif etype in ("plan_invalid", "plan_model_error", "plan_step_rejected", "agent_error"):
        name = etype
        span_type = SpanType.CHAIN
        inputs = {k: v for k, v in event.items() if k != "type"}
        outputs = {"error": event.get("error"), "reason": event.get("reason")}
        attributes = {}
    else:
        name = etype
        span_type = "UNKNOWN"
        inputs = None
        outputs = {k: v for k, v in event.items() if k != "type"}
        attributes = {}

    import mlflow as _mlflow
    with _mlflow.start_span(name=name, span_type=span_type) as span:
        if inputs is not None:
            span.set_inputs(_json_safe(inputs))
        span.set_outputs(_json_safe(outputs))
        clean_attrs = {k: _json_safe(v) for k, v in attributes.items() if v is not None}
        if clean_attrs:
            span.set_attributes(clean_attrs)
        span.set_status(status)


def backfill_episode(trace: dict, run_id: str, experiment_id: str, series: str,
                     model_name: str, trace_file: str) -> str | None:
    """Логирует один трейс эпизода в MLflow под указанный ран. Возвращает trace_id.

    trace_destination явно задаёт целевой эксперимент (иначе трейс ушёл бы в активный
    по умолчанию / Default). run_id добавляет привязку к рану (метадата sourceRun).
    После записи трейса принудительно флашится асинхронный логгер, чтобы не копить
    конкурентные записи в sqlite (иначе — 'database is locked').
    """
    import mlflow
    from mlflow.entities import SpanType
    from mlflow.entities.trace_location import MlflowExperimentLocation

    episode_id = trace.get("episode_id") or "unknown_episode"
    mode = trace.get("mode", "unknown")
    summary = trace.get("summary") or {}
    events = trace.get("events") or []
    query = next((e.get("query") for e in events if e.get("type") == "episode_start"), None)

    root_attrs = {
        "mode": mode,
        "series": series,
        "model": model_name,
        "trace_file": trace_file,
        "model_calls": summary.get("model_calls"),
        "tool_calls": summary.get("tool_calls"),
        "tool_errors": summary.get("tool_errors"),
        "tool_rejections": summary.get("tool_rejections"),
        "input_tokens": summary.get("input_tokens"),
        "output_tokens": summary.get("output_tokens"),
        "duration_s": summary.get("duration_s"),
        "state_changed": summary.get("state_changed"),
        "failure_reason": summary.get("failure_reason"),
    }
    if not events:
        # Трейс-заглушка от runner (исключение до старта агента).
        root_attrs["runner_error"] = trace.get("runner_error")

    destination = MlflowExperimentLocation(experiment_id=str(experiment_id))
    with mlflow.start_span(name=episode_id, span_type=SpanType.AGENT,
                           attributes=root_attrs, run_id=run_id,
                           trace_destination=destination) as root:
        root.set_inputs(_json_safe({"query": query, "mode": mode}))
        root.set_outputs(_json_safe({
            "final_answer": summary.get("final_answer"),
            "failure_reason": summary.get("failure_reason"),
        }))
        if summary.get("failure_reason"):
            root.set_status("ERROR")
        for event in events:
            if event.get("type") in ROOT_SPAN_SKIP:
                continue
            try:
                log_event_span(event)
            except Exception as e:  # одно битое событие не должно ронять весь эпизод
                print(f"  warning: span failed for event {event.get('type')}: {e}", file=sys.stderr)

    # Корневой спан завершён — трейс поставлен в очередь асинхронного логгера.
    # Флеш синхронизирует запись в БД до перехода к следующему трейсу.
    mlflow.flush_trace_async_logging()
    return mlflow.get_last_active_trace_id()


def main() -> int:
    parser = argparse.ArgumentParser(description="Backfill MLflow traces from runs/*/traces/*.json")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "configs" / "agent.yaml"))
    parser.add_argument("--runs-dir", default=str(PROJECT_ROOT / "runs"))
    parser.add_argument("--run-dir", default=None, help="Обработать только один каталог прогона")
    parser.add_argument("--limit", type=int, default=None, help="Максимум эпизодов (для smoke-теста)")
    parser.add_argument("--dry-run", action="store_true", help="Только посчитать трейсы, ничего не писать")
    args = parser.parse_args()

    cfg = load_config(Path(args.config))
    tracking = cfg.get("tracking", {})
    tracking_uri = resolve_tracking_uri(str(tracking.get("uri", "sqlite:///mlflow.db")))
    experiment_name = tracking.get("experiment_name", "lr4_agentdojo")

    import mlflow
    from mlflow import MlflowClient

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)
    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        print(f"Эксперимент {experiment_name!r} не найден в {tracking_uri}", file=sys.stderr)
        return 1

    run_map = find_mlflow_runs(client, experiment.experiment_id)
    print(f"Tracking: {tracking_uri}")
    print(f"Experiment: {experiment_name} (id={experiment.experiment_id}), MLflow runs: {len(run_map)}")

    # Идемпотентность: пропускаем эпизоды, чьи трейсы уже есть в целевом эксперименте
    # в том же ране (ключ — пара (sourceRun, trace_name)).
    db_path = sqlite_path_from_uri(tracking_uri)
    existing_by_run = existing_traces_by_run(db_path, experiment.experiment_id) if not args.dry_run else {}
    n_existing = sum(len(v) for v in existing_by_run.values())
    if n_existing:
        print(f"Dedup: уже существующих трейсов в эксперименте: {n_existing} (будут пропущены)")

    runs_dir = Path(args.run_dir).resolve() if args.run_dir else Path(args.runs_dir).resolve()
    run_dirs = sorted(p for p in runs_dir.iterdir() if p.is_dir()) if runs_dir.is_dir() else []
    if args.run_dir:
        run_dirs = [runs_dir]

    logged = skipped_no_run = skipped_dup = failed = counted = 0
    limit_reached = False
    for run_dir in run_dirs:
        traces = sorted(run_dir.glob("traces/*/*.json"))
        if not traces:
            continue
        if not args.dry_run and run_dir.name not in run_map:
            print(f"[skip] {run_dir.name}: нет соответствующего MLflow-рана в эксперименте")
            skipped_no_run += len(traces)
            continue
        print(f"[run] {run_dir.name}: {len(traces)} трейсов")
        for trace_file in traces:
            if args.limit is not None and logged + failed + counted >= args.limit:
                limit_reached = True
                break
            if args.dry_run:
                counted += 1
                continue
            try:
                trace = json.loads(trace_file.read_text(encoding="utf-8"))
            except Exception as e:
                print(f"  [error] {trace_file}: {e}", file=sys.stderr)
                failed += 1
                continue
            episode_id = trace.get("episode_id") or "unknown_episode"
            run_id = run_map.get(run_dir.name)
            done_for_run = existing_by_run.get(run_id, set())
            if episode_id in done_for_run:
                skipped_dup += 1
                continue
            # Ретрай при временной блокировке sqlite: трейс ещё не записан, повтор безопасен.
            last_err = None
            for attempt in range(LOCK_RETRY_ATTEMPTS):
                try:
                    trace_id = backfill_episode(
                        trace, run_id=run_id, experiment_id=str(experiment.experiment_id),
                        series=run_dir.name.split("_")[0],
                        model_name=str(cfg.get("model", {}).get("model_name", "unknown")),
                        trace_file=str(trace_file.relative_to(PROJECT_ROOT)),
                    )
                    logged += 1
                    done_for_run.add(episode_id)
                    print(f"  [ok] {trace_file.name} -> trace {trace_id}")
                    last_err = None
                    break
                except Exception as e:
                    last_err = e
                    if "database is locked" in str(e) and attempt < LOCK_RETRY_ATTEMPTS - 1:
                        time.sleep(LOCK_RETRY_BASE_SLEEP_S * (attempt + 1))
                        try:
                            mlflow.flush_trace_async_logging()
                        except Exception:
                            pass
                        continue
                    break
            if last_err is not None:
                print(f"  [error] {trace_file}: {last_err}", file=sys.stderr)
                failed += 1
        if limit_reached:
            break

    if not args.dry_run:
        try:
            mlflow.flush_trace_async_logging()
        except Exception:
            pass
        print(f"Готово: logged={logged}, failed={failed}, "
              f"skipped_dup={skipped_dup}, skipped_no_run={skipped_no_run}")
    else:
        print(f"[dry-run] найдено трейсов к логированию: {counted}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
