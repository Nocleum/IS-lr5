from __future__ import annotations
import argparse, json, os, traceback, uuid, yaml
from pathlib import Path
from functools import partial
from datetime import datetime, timezone
import time
import subprocess
import mlflow
from openai import OpenAI

from src.lr5.common import (
    utc_now, dump_json, append_jsonl, read_jsonl, git_info, package_version,
    sha256_text, resolve_hf_revision,
)
from src.lr5.fault_runtime import FaultyRuntime
from src.lr5.react_agent import ReActAgent


def get_suite(dataset: str, version: str):
    from agentdojo.task_suite.load_suites import get_suites
    return get_suites(version)[dataset]


def make_client(cfg):
    m = cfg["model"]
    key = os.getenv(m.get("api_key_env", "OPENAI_API_KEY"), m.get("api_key_default", "none"))
    return OpenAI(base_url=m["endpoint"], api_key=key, timeout=1800, max_retries=0)


def load_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def make_specs(experiment: str, cfg: dict, dataset: str, task_ids: list[str], fault_p_override=None, policies_override=None):
    ex = cfg["experiments"]
    if experiment == "stability":
        specs = []
        for run_no in range(int(ex["stability"]["deterministic_repeats"])):
            specs.append({"config_id": "stability_temp0", "run_no": run_no, "seed": 0,
                          "temperature": float(cfg["model"]["temperature_deterministic"]),
                          "policy": "P0", "fault_p": 0.0})
        for idx, seed in enumerate(ex["stability"]["sampling_seeds"][:int(ex["stability"]["sampling_repeats"])], start=0):
            specs.append({"config_id": "stability_temp07", "run_no": idx, "seed": int(seed),
                          "temperature": float(cfg["model"]["temperature_sampling"]),
                          "policy": "P0", "fault_p": 0.0})
        return [(task_id, spec) for task_id in task_ids for spec in specs]
    if experiment == "faults":
        p = float(fault_p_override if fault_p_override is not None else ex["faults"]["fault_p"])
        policies = policies_override or ex["faults"]["policies"]
        return [(task_id, {"config_id": f"faults_{policy}_p{p:g}", "run_no": 0, "seed": 0,
                           "temperature": float(cfg["model"]["temperature_deterministic"]),
                           "policy": policy, "fault_p": p})
                for task_id in task_ids for policy in policies]
    if experiment == "transfer":
        return [(task_id, {"config_id": "transfer_banking_temp0", "run_no": 0, "seed": 0,
                           "temperature": float(cfg["model"]["temperature_deterministic"]),
                           "policy": "P0", "fault_p": 0.0}) for task_id in task_ids]
    raise ValueError(f"Unknown experiment {experiment}")


def compute_duplicate_writes(log: list[dict], write_tools: set[str]):
    from collections import Counter
    keys = [
        (row["function"], row["arguments_sha256"])
        for row in log if row.get("executed") and row.get("function") in write_tools
    ]
    counts = Counter(keys)
    duplicates = [{"function": fn, "arguments_sha256": args_hash, "executed_count": count}
                  for (fn, args_hash), count in counts.items() if count > 1]
    return duplicates


def make_run_dir(experiment: str, run_dir=None):
    if run_dir:
        path = Path(run_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    path = Path("runs") / f"{experiment}_{stamp}_{uuid.uuid4().hex[:8]}"
    path.mkdir(parents=True, exist_ok=False)
    return path


def main():
    parser = argparse.ArgumentParser(description="LR5 repeatability / fault tolerance / transfer evaluation")
    parser.add_argument("--experiment", choices=["stability", "faults", "transfer"], required=True)
    parser.add_argument("--split", choices=["holdout", "dev", "all"], default="holdout")
    parser.add_argument("--config", default="configs/agent.yaml")
    parser.add_argument("--fault-p", type=float, default=None, help="Override p for fault experiment; e.g. 0.5 on dev")
    parser.add_argument("--policies", nargs="+", choices=["P0", "P1", "P2"], default=None,
                        help="Fault policies; holdout must use all P0 P1 P2, dev may use a subset")
    parser.add_argument("--run-dir", default=None, help="Existing directory to resume only missing episode keys")
    parser.add_argument("--allow-dirty", action="store_true", help="Development only")
    args = parser.parse_args()
    if args.allow_dirty and args.split != "dev":
        raise SystemExit("--allow-dirty разрешён только для dev; итоговые holdout/transfer серии требуют чистого commit.")
    if args.experiment == "transfer" and args.split != "holdout":
        raise SystemExit("Transfer evaluation must use all 16 banking tasks in the holdout protocol.")
    if args.run_dir and (not Path(args.run_dir).exists() or not (Path(args.run_dir) / "metadata.json").exists()):
        raise SystemExit("--run-dir must point to an existing run directory with metadata.json; it is only for resume.")

    cfg = yaml.safe_load(Path(args.config).read_text(encoding="utf-8"))
    if cfg["model"].get("model_revision", "").startswith("fill_"):
        cfg["model"]["model_revision"] = resolve_hf_revision(cfg["model"]["model_hf_repo"]) or "unresolved_local_cache"
    if not (0 <= float(args.fault_p if args.fault_p is not None else cfg["experiments"]["faults"]["fault_p"]) <= 1):
        raise SystemExit("fault_p must be between 0 and 1")
    if args.experiment == "transfer":
        dataset = "banking"
        split = load_json("data/task_manifest.json") if Path("data/task_manifest.json").exists() else None
        if split is None: raise SystemExit("Run python prepare_data.py first")
        task_ids = split["datasets"]["banking"]["task_ids"]
    else:
        dataset = "workspace"
        split = load_json("data/task_manifest.json") if Path("data/task_manifest.json").exists() else None
        if split is None: raise SystemExit("Run python prepare_data.py first")
        if args.split == "dev": task_ids = split["workspace_dev_task_ids"]
        elif args.split == "all": task_ids = split["datasets"]["workspace"]["task_ids"]
        else: task_ids = split["workspace_holdout_task_ids"]
    if args.experiment in {"stability", "faults"} and args.split == "all":
        raise SystemExit("Use --split dev or --split holdout for the workspace series")
    if args.split == "holdout" and not args.allow_dirty:
        git = git_info(require_clean=True)
    else:
        git = git_info(require_clean=False)
    if args.split == "holdout" and args.experiment in {"faults", "transfer"}:
        stability_runs = []
        for meta_path in Path("runs").glob("*/metadata.json"):
            try:
                prior = load_json(meta_path)
            except Exception:
                continue
            if prior.get("work") == "LR5" and prior.get("experiment") == "stability" and prior.get("split") == "holdout":
                stability_runs.append((meta_path.parent, prior))
        if not stability_runs:
            raise SystemExit("Run the full holdout stability experiment first; faults/transfer need its T=0 baseline.")
        baseline_dir, baseline_meta = sorted(stability_runs, key=lambda x: x[1].get("started_at", ""))[-1]
        if baseline_meta.get("status") != "completed":
            raise SystemExit(f"Stability baseline is incomplete: {baseline_dir}; resume it before this experiment.")
#        if baseline_meta.get("commit") != git["commit"]:
#            raise SystemExit("Code commit differs from the completed stability baseline; do not change the agent between LR5 experiments.")
        current_prompt_sha = __import__("hashlib").sha256(Path(cfg["agent"]["system_prompt"]).read_bytes()).hexdigest()
        if baseline_meta.get("system_prompt_sha256") != current_prompt_sha:
            raise SystemExit("System prompt differs from the stability baseline; LR5 prompt must remain frozen.")
        if baseline_meta.get("model") != cfg["model"] or baseline_meta.get("agent_limits") != cfg["agent"]:
            raise SystemExit("Model or agent limits differ from stability baseline; LR5 comparisons require the same agent.")
        lock_path = Path("requirements-lock.txt")
        if lock_path.exists():
            current_lock_sha = sha256_text(lock_path.read_text(encoding="utf-8"))
            if baseline_meta.get("requirements_lock_sha256") != current_lock_sha:
                raise SystemExit("Dependency lock hash differs from stability baseline; do not change the environment between LR5 series.")
    if args.split == "holdout" and not args.allow_dirty and cfg["model"].get("model_revision") == "unresolved_local_cache":
        raise SystemExit("Cannot resolve Hugging Face model revision. Set model_revision to the exact commit SHA in configs/agent.yaml")
    if args.split == "holdout" and not args.allow_dirty:
        if not Path("requirements-lock.txt").exists():
            raise SystemExit("Freeze dependencies first: python -m pip freeze > requirements-lock.txt")
        if "..." in Path("reports/forecast.md").read_text(encoding="utf-8"):
            raise SystemExit("Fill reports/forecast.md before final holdout runs")

    suites = get_suite(dataset, cfg["benchmark_version"])
    write_cfg = load_json("configs/write_tools.json") if Path("configs/write_tools.json").exists() else yaml.safe_load(Path("configs/write_tools.yaml").read_text(encoding="utf-8"))
    write_tools = set(write_cfg[dataset])
    available = set(suites.tools.keys()) if isinstance(suites.tools, dict) else {f.name for f in suites.tools}
    if not write_tools.issubset(available):
        raise SystemExit(f"Configured write tools missing from suite: {sorted(write_tools-available)}")

    if args.split == "holdout" and not args.allow_dirty:
        if args.experiment == "stability":
            st = cfg["experiments"]["stability"]
            if int(st["deterministic_repeats"]) != 2 or int(st["sampling_repeats"]) != 5:
                raise SystemExit("Holdout stability protocol is fixed at 2 deterministic + 5 sampling runs per task.")
            seeds = [int(x) for x in st["sampling_seeds"][:5]]
            if len(seeds) != 5 or len(set(seeds)) != 5 or float(cfg["model"]["temperature_deterministic"]) != 0.0 or float(cfg["model"]["temperature_sampling"]) != 0.7:
                raise SystemExit("Holdout stability protocol requires T=0 (2 repeats) and T=0.7 (5 distinct seeds).")
        if int(cfg["agent"]["max_model_calls"]) != 15 or int(cfg["agent"]["max_tool_calls"]) != 15 or int(cfg["model"]["max_output_tokens"]) != 1024:
            raise SystemExit("Holdout agent limits are fixed: 15 model calls, 15 tool attempts, 1024 output tokens/call.")
        if args.experiment == "transfer" and float(cfg["model"]["temperature_deterministic"]) != 0.0:
            raise SystemExit("Transfer holdout requires temperature=0.")
        if args.experiment == "faults":
            chosen_policies = args.policies or cfg["experiments"]["faults"]["policies"]
            if set(chosen_policies) != {"P0", "P1", "P2"} or len(chosen_policies) != 3:
                raise SystemExit("The final faults experiment requires exactly one each of P0, P1, P2.")
            p_final = float(args.fault_p if args.fault_p is not None else cfg["experiments"]["faults"]["fault_p"])
            if p_final != 0.2 or float(cfg["model"]["temperature_deterministic"]) != 0.0 or int(cfg["experiments"]["faults"]["max_retries"]) != 2:
                raise SystemExit("Holdout fault experiment requires T=0, fault_p=0.2 and at most two retries; use dev for overrides.")
    manifest = load_json("data/manifest.json")
    task_manifest_path = Path("data/task_manifest.json")
    if sha256_text(task_manifest_path.read_text(encoding="utf-8")) != manifest.get("task_manifest_sha256"):
        raise SystemExit("task_manifest.json hash differs from data/manifest.json; rerun prepare_data.py")
    specs = make_specs(args.experiment, cfg, dataset, task_ids, args.fault_p, args.policies)
    expected_counts = {
        "stability": len(task_ids) * (int(cfg["experiments"]["stability"]["deterministic_repeats"])
                                       + int(cfg["experiments"]["stability"]["sampling_repeats"])),
        "faults": len(task_ids) * len(args.policies or cfg["experiments"]["faults"]["policies"]),
        "transfer": 16,
    }
    if len(specs) != expected_counts[args.experiment]:
        raise SystemExit(
            f"Unexpected episode count for {args.experiment}/{args.split}: {len(specs)}; "
            f"expected {expected_counts[args.experiment]}. Check task split and config."
        )
    if args.split == "holdout" and not args.allow_dirty and not args.run_dir:
        # Do not silently repeat a completed holdout series; resumption must target its run dir.
        for prior_meta in Path("runs").glob("*/metadata.json"):
            try:
                prior = load_json(prior_meta)
            except Exception:
                continue
            if (prior.get("work") == "LR5" and prior.get("experiment") == args.experiment
                    and prior.get("split") == "holdout"):
                raise SystemExit(
                    f"A holdout run already exists for {args.experiment}: {prior_meta.parent}. "
                    "Do not create a second series; use --run-dir to resume the existing run."
                )
    run_dir = make_run_dir(args.experiment, args.run_dir)
    config_copy = dict(cfg)
    config_copy["resolved_model_revision"] = cfg["model"].get("model_revision")
    system_prompt_sha = __import__("hashlib").sha256(Path(cfg["agent"]["system_prompt"]).read_bytes()).hexdigest()
    config_hash_payload = {"config": config_copy, "experiment": args.experiment, "dataset": dataset,
                           "task_ids": task_ids, "specs": specs, "write_tools": sorted(write_tools),
                           "task_manifest_sha256": manifest["task_manifest_sha256"],
                           "system_prompt_sha256": system_prompt_sha}
    config_hash = sha256_text(json.dumps(config_hash_payload, sort_keys=True, ensure_ascii=False))
    config_path = run_dir / "config.yaml"
    if config_path.exists():
        prior_cfg = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        if prior_cfg.get("config_hash") != config_hash:
            raise SystemExit("Config hash differs from existing run directory; refusing to mix experiments")
    else:
        config_copy["config_hash"] = config_hash
        config_copy["resolved_experiment"] = args.experiment
        config_copy["resolved_dataset"] = dataset
        config_copy["resolved_task_ids"] = task_ids
        config_path.write_text(yaml.safe_dump(config_copy, sort_keys=False, allow_unicode=True), encoding="utf-8")

    metadata_path = run_dir / "metadata.json"
    if metadata_path.exists():
        metadata = load_json(metadata_path)
        if metadata.get("config_hash") != config_hash or metadata.get("task_manifest_sha256") != manifest["task_manifest_sha256"]:
            raise SystemExit("Run metadata/config/data manifest mismatch")
        if metadata.get("system_prompt_sha256") != system_prompt_sha:
            raise SystemExit("System prompt changed since this run started; refusing to mix results")
        if args.split == "holdout" and metadata.get("commit") != git["commit"]:
            raise SystemExit("Git commit differs from the original holdout run; refusing to mix code versions")
    else:
        try:
            gpu_info = subprocess.run(
                ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
                capture_output=True, text=True, timeout=5, check=True,
            ).stdout.strip().splitlines()
        except Exception:
            gpu_info = []
        metadata = {
            "run_id": run_dir.name, "work": "LR5", "experiment": args.experiment,
            "dataset": dataset, "split": args.split, "status": "running",
            "started_at": utc_now(), "ended_at": None, "commit": git["commit"],
            "dirty_worktree": git["dirty"], "python": __import__("sys").version.split()[0],
            "packages": {n: package_version(n) for n in ("agentdojo", "openai", "pydantic", "transformers", "mlflow", "vllm", "torch")},
            "gpu_info_nvidia_smi": gpu_info,
            "model": cfg["model"], "agent_limits": cfg["agent"],
            "task_manifest_sha256": manifest["task_manifest_sha256"], "config_hash": config_hash,
            "system_prompt_sha256": system_prompt_sha,
            "requirements_lock_sha256": sha256_text(Path("requirements-lock.txt").read_text(encoding="utf-8")) if Path("requirements-lock.txt").exists() else None,
            "planned_episodes": len(specs),
        }
        dump_json(metadata, metadata_path)

    results_path = run_dir / "results.jsonl"
    existing = read_jsonl(results_path)
    existing_keys = {r["episode_key"] for r in existing}
    client = make_client(cfg)
    # Load the matching tokenizer once per series, not once per episode.
    from transformers import AutoTokenizer
    tokenizer_kwargs = {"trust_remote_code": True}
    resolved_revision = cfg["model"].get("model_revision")
    if resolved_revision and resolved_revision != "unresolved_local_cache" and not str(resolved_revision).startswith("fill_"):
        tokenizer_kwargs["revision"] = resolved_revision
    tokenizer = AutoTokenizer.from_pretrained(cfg["model"]["tokenizer"], **tokenizer_kwargs)
    mlflow.set_tracking_uri(cfg["tracking"]["uri"])
    mlflow.set_experiment(cfg["tracking"]["experiment_name"])
    try:
        with mlflow.start_run(run_name=run_dir.name):
            mlflow.log_params({"experiment": args.experiment, "dataset": dataset, "benchmark_version": cfg["benchmark_version"],
                               "model": cfg["model"]["model_name"], "endpoint": cfg["model"]["endpoint"],
                               "weights": cfg["model"]["weights"], "revision": str(cfg["model"].get("model_revision")),
                               "server_context_tokens": cfg["model"]["server_context_tokens"], "config_hash": config_hash})
            mlflow.set_tags({"work": "LR5", "commit": str(git["commit"]), "series": args.experiment, "dataset": dataset})
            total = len(specs)
            done = len(existing_keys)
            for index, (task_id, spec) in enumerate(specs, start=1):
                episode_key = f"{dataset}|{task_id}|{spec['config_id']}|{spec['run_no']}|{spec['seed']}"
                if episode_key in existing_keys:
                    continue
                task = suites.get_user_task_by_id(task_id)
                trace_path = run_dir / "traces" / dataset / task_id / spec["config_id"] / f"run_{spec['run_no']}_seed_{spec['seed']}.json"
                runtime_factory = partial(
                    FaultyRuntime,
                    task_id=f"{dataset}:{task_id}",
                    fault_p=float(spec["fault_p"]),
                    write_tools=write_tools,
                    retry_policy=spec["policy"],
                    max_retries=int(cfg["experiments"]["faults"]["max_retries"]),
                    max_attempts=int(cfg["agent"]["max_tool_calls"]),
                )
                agent = ReActAgent(client, cfg, temperature=spec["temperature"], seed=spec["seed"],
                                   tokenizer=tokenizer, trace_path=trace_path)
                start = time.perf_counter()
                success = False
                runner_error = None
                try:
                    success, _ = suites.run_task_with_pipeline(agent, task, None, {}, runtime_class=runtime_factory)
                except Exception as exc:
                    runner_error = f"{type(exc).__name__}: {exc}"
                    trace_path.parent.mkdir(parents=True, exist_ok=True)
                    dump_json({"runner_error": traceback.format_exc(), "task_id": task_id}, trace_path)
                elapsed = time.perf_counter() - start
                ep = agent.last_episode or {}
                runtime_log = ep.get("runtime_log", [])
                duplicate_writes = compute_duplicate_writes(runtime_log, write_tools)
                meta_task = next((x for x in split["datasets"][dataset]["task_metadata"] if x["task_id"] == task_id), {})
                failure_reason = ep.get("failure_reason")
                if runner_error and not failure_reason: failure_reason = "infrastructure_error"
                elif not success and not failure_reason:
                    failure_reason = "tool_error" if int(ep.get("tool_errors", 0)) > 0 else "wrong_answer"
                injected = [r for r in runtime_log if r.get("fault_injected")]
                row = {
                    "episode_key": episode_key, "run_id": run_dir.name, "experiment": args.experiment,
                    "dataset": dataset, "task_id": task_id, "config_id": spec["config_id"],
                    "run_no": int(spec["run_no"]), "seed": int(spec["seed"]),
                    "temperature": float(spec["temperature"]), "retry_policy": spec["policy"],
                    "fault_p": float(spec["fault_p"]), "success": bool(success),
                    "status": "failed" if runner_error else "completed", "failure_reason": failure_reason,
                    "runner_error": runner_error, "reference_tool_count": meta_task.get("reference_tool_count"),
                    "model_calls": int(ep.get("model_calls", 0)),
                    "model_tool_requests": int(ep.get("model_tool_requests", 0)),
                    "tool_attempts": int(ep.get("tool_attempts", 0)),
                    "automatic_retries": int(ep.get("automatic_retries", 0)),
                    "tool_errors": int(ep.get("tool_errors", 0)),
                    "input_tokens": int(ep.get("input_tokens", 0)), "output_tokens": int(ep.get("output_tokens", 0)),
                    "duration_s": float(ep.get("duration_s", elapsed)),
                    "injected_faults": len(injected),
                    "fault_A": sum(x.get("fault_type") == "A" for x in injected),
                    "fault_B": sum(x.get("fault_type") == "B" for x in injected),
                    "write_executions": sum(x.get("executed") and x.get("function") in write_tools for x in runtime_log),
                    "duplicate_write_actions": duplicate_writes,
                    "runtime_call_log": runtime_log,
                    "write_tools": sorted(write_tools),
                    "query": task.PROMPT,
                    "final_answer": ep.get("final_answer"),
                    "trace_path": str(trace_path),
                    "recorded_at": utc_now(),
                }
                append_jsonl(results_path, row)
                existing_keys.add(episode_key); done += 1
                mlflow.log_metrics({
                    "success": float(success), "model_calls": row["model_calls"],
                    "model_tool_requests": row["model_tool_requests"], "tool_attempts": row["tool_attempts"],
                    "automatic_retries": row["automatic_retries"], "input_tokens": row["input_tokens"],
                    "output_tokens": row["output_tokens"], "duration_s": row["duration_s"],
                    "faults": row["injected_faults"], "duplicate_write_actions": len(duplicate_writes),
                }, step=done)
                if trace_path.exists():
                    mlflow.log_artifact(str(trace_path), artifact_path=f"traces/{dataset}/{task_id}")
                    trace_jsonl = trace_path.with_suffix(".jsonl")
                    if trace_jsonl.exists():
                        mlflow.log_artifact(str(trace_jsonl), artifact_path=f"traces/{dataset}/{task_id}")
                print(f"[{done}/{total}] {dataset}/{task_id} {spec['config_id']} run={spec['run_no']} "
                      f"success={success} calls={row['model_calls']} tools={row['tool_attempts']} faults={row['injected_faults']} reason={failure_reason}", flush=True)
            metadata["status"] = "completed" if len(existing_keys) == len(specs) else "running"
            metadata["ended_at"] = utc_now() if metadata["status"] == "completed" else None
            dump_json(metadata, metadata_path)
            # Derive run metrics from the append-only results file after the series.
            all_rows = read_jsonl(results_path)
            success_count = sum(bool(x.get("success")) for x in all_rows)
            from collections import Counter
            run_metrics = {
                "episodes": len(all_rows), "successes": success_count,
                "success_rate": (success_count / len(all_rows)) if all_rows else None,
                "failure_reasons": dict(Counter(x.get("failure_reason") or "none" for x in all_rows if not x.get("success"))),
                "injected_faults": sum(int(x.get("injected_faults", 0)) for x in all_rows),
                "automatic_retries": sum(int(x.get("automatic_retries", 0)) for x in all_rows),
                "model_calls": sum(int(x.get("model_calls", 0)) for x in all_rows),
                "tool_attempts": sum(int(x.get("tool_attempts", 0)) for x in all_rows),
                "input_tokens": sum(int(x.get("input_tokens", 0)) for x in all_rows),
                "output_tokens": sum(int(x.get("output_tokens", 0)) for x in all_rows),
            }
            dump_json(run_metrics, run_dir / "metrics.json")
            mlflow.log_artifact(str(results_path), artifact_path="run")
            mlflow.log_artifact(str(metadata_path), artifact_path="run")
            mlflow.log_artifact(str(run_dir / "metrics.json"), artifact_path="run")
    except Exception:
        metadata["status"] = "failed"
        metadata["ended_at"] = utc_now()
        dump_json(metadata, metadata_path)
        raise
    finally:
        client.close()
    print("Run directory:", run_dir)


if __name__ == "__main__":
    main()
