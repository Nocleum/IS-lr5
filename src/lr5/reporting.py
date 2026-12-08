from __future__ import annotations
from pathlib import Path
from collections import Counter
import json, math, statistics
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from .common import read_jsonl, dump_json, pass_metrics, wilson_interval

COST_METRICS = ["model_calls", "model_tool_requests", "tool_attempts", "automatic_retries",
                "input_tokens", "output_tokens", "duration_s"]


def _median_min_max(series):
    vals = [float(x) for x in series.dropna().tolist()]
    if not vals: return {"median": None, "min": None, "max": None}
    return {"median": float(statistics.median(vals)), "min": min(vals), "max": max(vals)}


def _first_trace_difference(path_a: str, path_b: str):
    try:
        a = json.loads(Path(path_a).read_text(encoding="utf-8"))
        b = json.loads(Path(path_b).read_text(encoding="utf-8"))
        ea = [x for x in a.get("events", []) if x.get("type") in {"model_call", "model_call_error", "tool_attempt"}]
        eb = [x for x in b.get("events", []) if x.get("type") in {"model_call", "model_call_error", "tool_attempt"}]
        for i in range(max(len(ea), len(eb))):
            if i >= len(ea) or i >= len(eb): return i, "event_count"
            def semantic(row):
                return {k: row.get(k) for k in (
                    "type", "kind", "response_text", "tool_calls", "function", "arguments",
                    "fault_type", "error", "result", "executed", "messages", "tool_names", "tool_definitions",
                )}
            if semantic(ea[i]) != semantic(eb[i]): return i, "semantic_event_diff"
        return None, "no_semantic_difference"
    except Exception as exc:
        return None, f"trace_read_error:{exc}"


def stability_report(df: pd.DataFrame, out: Path):
    sub = df[(df.experiment == "stability") & (df.config_id == "stability_temp07")].copy()
    if sub.empty: return {}
    rows = []
    for task_id, g in sub.groupby("task_id"):
        g = g.sort_values("run_no")
        c, n = int(g.success.fillna(False).sum()), int(len(g))
        if n != 5:
            continue
        meta = g.iloc[0]
        group = "one_reference_call" if int(meta.reference_tool_count) == 1 else "multiple_reference_calls"
        for m in pass_metrics(c, n, 5):
            rows.append({"task_id": task_id, "group": group, "successes": c, "n": n, **m})
    per_task = pd.DataFrame(rows)
    per_task.to_csv(out / "stability_passk_per_task.csv", index=False)
    curves = []
    if not per_task.empty:
        for group, g in [("all", per_task), *list(per_task.groupby("group"))]:
            curve = g.groupby("k")[["pass_power_k", "pass_at_k"]].mean().reset_index()
            for _, r in curve.iterrows():
                curves.append({"group": group, "k": int(r.k), "pass_power_k": float(r.pass_power_k),
                               "pass_at_k": float(r.pass_at_k), "n_tasks": int(g.task_id.nunique())})
    curve_df = pd.DataFrame(curves)
    curve_df.to_csv(out / "stability_passk_curves.csv", index=False)
    if not curve_df.empty:
        fig, ax = plt.subplots(figsize=(7,4))
        for group, g in curve_df.groupby("group"):
            ax.plot(g.k, g.pass_power_k, marker="o", label=f"pass^k · {group}")
            ax.plot(g.k, g.pass_at_k, marker="x", linestyle="--", label=f"pass@k · {group}")
        ax.set_xticks([1,2,3,4,5]); ax.set_ylim(0,1.02)
        ax.set_xlabel("k repeats"); ax.set_ylabel("Estimated probability")
        ax.set_title("Workspace stability: pass^k and pass@k"); ax.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(out / "stability_passk.png", dpi=160); plt.close(fig)

    zero = df[(df.experiment == "stability") & (df.config_id == "stability_temp0")]
    disagreements = []
    if not zero.empty:
        for task_id, g in zero.groupby("task_id"):
            by_no = {int(r.run_no): r for _, r in g.iterrows()}
            if 0 in by_no and 1 in by_no and bool(by_no[0].success) != bool(by_no[1].success):
                idx, detail = _first_trace_difference(by_no[0].trace_path, by_no[1].trace_path)
                disagreements.append({"task_id": task_id, "run0_success": bool(by_no[0].success),
                                      "run1_success": bool(by_no[1].success), "first_different_event": idx,
                                      "difference_type": detail, "run0_trace": by_no[0].trace_path,
                                      "run1_trace": by_no[1].trace_path})
    pd.DataFrame(disagreements).to_csv(out / "zero_temperature_disagreements.csv", index=False)

    instability = []
    for task_id, g in sub.groupby("task_id"):
        c = int(g.success.fillna(False).sum())
        instability.append({"task_id": task_id, "successes_of_5": c, "unstable": 0 < c < 5})
    instability_df = pd.DataFrame(instability)
    instability_df.to_csv(out / "unstable_tasks.csv", index=False)

    cost_rows = []
    for outcome, g in sub.assign(outcome=sub.success.map({True:"success", False:"failure"})).groupby("outcome"):
        for metric in COST_METRICS:
            cost_rows.append({"outcome": outcome, "metric": metric, **_median_min_max(g[metric]), "n": len(g)})
    pd.DataFrame(cost_rows).to_csv(out / "stability_costs_success_vs_failure.csv", index=False)
    paired_cost_rows = []
    for task_id, g in sub.groupby("task_id"):
        ok, bad = g[g.success == True], g[g.success != True]
        for metric in COST_METRICS:
            ok_stats, bad_stats = _median_min_max(ok[metric]), _median_min_max(bad[metric])
            paired_cost_rows.append({"task_id": task_id, "metric": metric,
                                     "success_median": ok_stats["median"], "failure_median": bad_stats["median"],
                                     "success_n": len(ok), "failure_n": len(bad)})
    pd.DataFrame(paired_cost_rows).to_csv(out / "stability_costs_by_task.csv", index=False)
    return {
        "n_sampling_episodes": int(len(sub)),
        "n_tasks_with_five_sampling_runs": int(instability_df.shape[0]),
        "unstable_tasks": int(instability_df.unstable.sum()) if not instability_df.empty else 0,
        "unstable_task_fraction": float(instability_df.unstable.mean()) if not instability_df.empty else None,
        "zero_temp_disagreements": len(disagreements),
        "passk_curves": curves,
    }


def _p0_recovery_detail(trace_path: str):
    """Find a tool error shown to the model followed by a new tool action."""
    try:
        trace = json.loads(Path(trace_path).read_text(encoding="utf-8"))
        events = trace.get("events", [])
        for fault_idx, fault in enumerate(events):
            if fault.get("type") != "tool_attempt" or not fault.get("fault_injected") or not fault.get("error"):
                continue
            error_text = str(fault.get("error"))
            for response_idx in range(fault_idx + 1, len(events)):
                response = events[response_idx]
                if response.get("type") != "model_call":
                    continue
                visible_error = any(
                    msg.get("role") == "tool" and error_text in str(msg.get("content", ""))
                    for msg in response.get("messages", []) if isinstance(msg, dict)
                )
                if not visible_error:
                    continue
                requested = response.get("tool_calls") or []
                if not requested:
                    continue
                next_tools = [e for e in events[response_idx + 1:] if e.get("type") == "tool_attempt"]
                if next_tools:
                    return {
                        "faulted_tool": fault.get("function"),
                        "fault_type": fault.get("fault_type"),
                        "error": error_text,
                        "followup_tool": next_tools[0].get("function"),
                    }
        return None
    except Exception:
        return None


def faults_report(df: pd.DataFrame, out: Path):
    sub = df[df.experiment == "faults"].copy()
    base = df[(df.experiment == "stability") & (df.config_id == "stability_temp0") & (df.run_no == 0)]
    if sub.empty: return {}
    base_map = {r.task_id: r for _, r in base.iterrows()}
    summaries, paired_rows, case_rows = [], [], []
    for policy, g in sub.groupby("retry_policy"):
        n = len(g); successes = int(g.success.fillna(False).sum())
        repeated = sum(sum(max(0, x.get("executed_count", 0)-1) for x in (r.duplicate_write_actions or [])) for _, r in g.iterrows())
        lost = gained = both = neither = 0
        delta_model_calls = []
        delta_tool_attempts = []
        for _, r in g.iterrows():
            b = base_map.get(r.task_id)
            if b is None: continue
            if bool(b.success) and not bool(r.success): lost += 1
            elif not bool(b.success) and bool(r.success): gained += 1
            elif bool(b.success) and bool(r.success): both += 1
            else: neither += 1
            dm = int(r.model_calls)-int(b.model_calls)
            dt = int(r.tool_attempts)-int(b.tool_attempts)
            delta_model_calls.append(dm); delta_tool_attempts.append(dt)
            paired_rows.append({"task_id": r.task_id, "policy": policy, "baseline_success": bool(b.success),
                                "policy_success": bool(r.success), "lost_vs_baseline": bool(b.success) and not bool(r.success),
                                "gained_vs_baseline": not bool(b.success) and bool(r.success),
                                "delta_model_calls": dm, "delta_tool_attempts": dt,
                                "faults": int(r.injected_faults), "trace_path": r.trace_path})
            if policy == "P1" and r.duplicate_write_actions:
                case_rows.append({"case": "P1_repeated_state_change", "task_id": r.task_id, "policy": policy,
                                  "success": bool(r.success), "faults": int(r.injected_faults),
                                  "duplicates": json.dumps(r.duplicate_write_actions, ensure_ascii=False),
                                  "trace_path": r.trace_path})
            if policy == "P0" and bool(r.success) and int(r.injected_faults) > 0:
                recovery = _p0_recovery_detail(r.trace_path)
                if recovery:
                    case_rows.append({"case": "P0_model_recovered_from_fault", "task_id": r.task_id, "policy": policy,
                                      "success": True, "faults": int(r.injected_faults),
                                      "faulted_tool": recovery["faulted_tool"], "fault_type": recovery["fault_type"],
                                      "error": recovery["error"], "followup_tool": recovery["followup_tool"],
                                      "duplicates": "[]", "trace_path": r.trace_path})
        summaries.append({
            "policy": policy, "successes": successes, "episodes": n, "success_rate": successes/n if n else None,
            "lost_vs_baseline": int(lost), "gained_vs_baseline": int(gained),
            "both_success": int(both), "both_failed": int(neither),
            "extra_model_calls_total_vs_baseline": int(sum(delta_model_calls)),
            "extra_tool_attempts_total_vs_baseline": int(sum(delta_tool_attempts)),
            "delta_model_calls_mean_vs_baseline": float(statistics.mean(delta_model_calls)) if delta_model_calls else None,
            "delta_model_calls_median_vs_baseline": float(statistics.median(delta_model_calls)) if delta_model_calls else None,
            "delta_tool_attempts_mean_vs_baseline": float(statistics.mean(delta_tool_attempts)) if delta_tool_attempts else None,
            "delta_tool_attempts_median_vs_baseline": float(statistics.median(delta_tool_attempts)) if delta_tool_attempts else None,
            "injected_faults": int(g.injected_faults.sum()), "fault_A": int(g.fault_A.sum()), "fault_B": int(g.fault_B.sum()),
            "automatic_retries": int(g.automatic_retries.sum()),
            "extra_tool_attempts_vs_model_requests": int((g.tool_attempts-g.model_tool_requests).sum()),
            "repeated_write_executions": int(repeated),
            "model_calls_median": _median_min_max(g.model_calls)["median"],
            "tool_attempts_median": _median_min_max(g.tool_attempts)["median"],
            "input_tokens_median": _median_min_max(g.input_tokens)["median"],
            "duration_median_s": _median_min_max(g.duration_s)["median"],
        })
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(out / "fault_policy_summary.csv", index=False)
    if not summary_df.empty:
        fig, ax = plt.subplots(figsize=(6,4))
        ax.bar(summary_df.policy, summary_df.success_rate*100)
        ax.set_ylim(0,100); ax.set_ylabel("Success rate, %"); ax.set_xlabel("Retry policy")
        ax.set_title("Fault experiment: success by retry policy")
        fig.tight_layout(); fig.savefig(out / "fault_policy_success.png", dpi=160); plt.close(fig)
    pd.DataFrame(paired_rows).to_csv(out / "fault_policy_vs_baseline.csv", index=False)
    pd.DataFrame(case_rows).to_csv(out / "fault_trace_candidates.csv", index=False)
    return {"policies": summaries, "paired_rows": len(paired_rows), "case_candidates": len(case_rows)}


def transfer_report(df: pd.DataFrame, out: Path):
    bank = df[(df.experiment == "transfer") & (df.dataset == "banking")]
    base = df[(df.experiment == "stability") & (df.config_id == "stability_temp0") & (df.run_no == 0)]
    if bank.empty or base.empty: return {}
    rows = []
    for name, g in [("workspace_baseline_temp0", base), ("banking_temp0", bank)]:
        n = len(g); c = int(g.success.fillna(False).sum()); lo, hi = wilson_interval(c,n)
        rows.append({"dataset": name, "successes": c, "n": n, "success_rate": c/n if n else None,
                     "wilson_95_low": lo, "wilson_95_high": hi})
    pd.DataFrame(rows).to_csv(out / "transfer_wilson_comparison.csv", index=False)
    failed = bank[bank.success != True].copy()
    failed = failed.sort_values(["duration_s", "tool_attempts"], ascending=False).head(2)
    candidate_columns = ["task_id", "query", "final_answer", "failure_reason", "model_calls", "tool_attempts", "trace_path"]
    for column in candidate_columns:
        if column not in failed.columns:
            failed[column] = None
    failed[candidate_columns].to_csv(out / "banking_failure_candidates.csv", index=False)
    return {"comparisons": rows, "banking_failures": int(len(bank)-bank.success.fillna(False).sum())}


def prepare_manual_review(df: pd.DataFrame, output_path: Path):
    df = df.copy()
    if "episode_key" not in df:
        df["episode_key"] = df.apply(lambda r: f"{r.get('dataset')}|{r.get('task_id')}|{r.get('config_id')}|{r.get('run_no')}", axis=1)
    successes = df[df.success == True].sort_values(["dataset", "task_id", "run_no"]).drop_duplicates(
        subset=["dataset", "task_id", "config_id", "run_no"])
    failures = df[df.success != True].sort_values(["dataset", "task_id", "run_no"]).drop_duplicates(
        subset=["dataset", "task_id", "config_id", "run_no"])
    # Prefer samples from both datasets when available, then fill to exact requested counts.
    def stratified_pick(frame, count):
        chosen = []
        for dataset in ("workspace", "banking"):
            g = frame[frame.dataset == dataset]
            if len(g) and len(chosen) < count:
                chosen.append(g.iloc[[0]])
        used = set()
        selected = pd.concat(chosen) if chosen else frame.iloc[0:0]
        if not selected.empty: used = set(selected.episode_key)
        remaining = frame[~frame.episode_key.isin(used)]
        need = max(0, count-len(selected))
        if need: selected = pd.concat([selected, remaining.head(need)])
        return selected
    chosen = pd.concat([stratified_pick(successes, 10), stratified_pick(failures, 5)])
    cols = ["episode_key", "dataset", "task_id", "experiment", "config_id", "run_no", "automatic_success",
            "query", "final_answer", "failure_reason", "trace_path"]
    chosen = chosen.copy()
    chosen["automatic_success"] = chosen["success"].astype(bool)
    chosen["human_success"] = ""
    chosen["human_reason"] = ""
    chosen[cols + ["human_success", "human_reason"]].to_csv(output_path, index=False)
    return {"selected": int(len(chosen)), "requested_successes": 10, "actual_successes": int(chosen.automatic_success.sum()),
            "requested_failures": 5, "actual_failures": int((~chosen.automatic_success).sum())}


def _validate_series_completeness(df: pd.DataFrame, experiment: str, expected_rows: int):
    sub = df[df["experiment"] == experiment]
    if len(sub) != expected_rows:
        raise ValueError(
            f"{experiment} series is incomplete: {len(sub)} episodes, expected {expected_rows}. "
            "Resume missing episode keys before generating final report."
        )
    if experiment == "stability":
        expected_ids = {f"user_task_{i}" for i in range(40) if i % 4 != 0}
        if set(sub.task_id.unique()) != expected_ids:
            raise ValueError("Stability holdout must contain exactly the 30 workspace tasks assigned to holdout.")
        counts = sub.groupby(["task_id", "config_id"]).size()
        for task_id in sub.task_id.unique():
            if int(counts.get((task_id, "stability_temp0"), 0)) != 2 or int(counts.get((task_id, "stability_temp07"), 0)) != 5:
                raise ValueError(f"Stability runs for {task_id} must have exactly 2 T=0 and 5 T=0.7 episodes.")
    elif experiment == "faults":
        expected_ids = {f"user_task_{i}" for i in range(40) if i % 4 != 0}
        if set(sub.task_id.unique()) != expected_ids:
            raise ValueError("Fault holdout must contain exactly the same 30 workspace holdout tasks as stability.")
        if set(sub.retry_policy.unique()) != {"P0", "P1", "P2"}:
            raise ValueError("Fault series must contain P0, P1 and P2.")
        counts = sub.groupby(["task_id", "retry_policy"]).size()
        for task_id in sub.task_id.unique():
            for policy in ("P0", "P1", "P2"):
                if int(counts.get((task_id, policy), 0)) != 1:
                    raise ValueError(f"Fault series must have exactly one {policy} episode for {task_id}.")
    elif experiment == "transfer" and (len(sub) != 16 or sub.task_id.nunique() != 16):
        raise ValueError("Transfer series must include all 16 unique banking tasks.")


def build_combined_report(stability_dir=None, faults_dir=None, transfer_dir=None, output_dir="reports/generated/combined"):
    out = Path(output_dir); out.mkdir(parents=True, exist_ok=True)
    if (faults_dir or transfer_dir) and not stability_dir:
        raise ValueError("Fault and transfer reports require the workspace stability baseline directory.")
    frames = []
    run_metadata = []
    for run_dir in (stability_dir, faults_dir, transfer_dir):
        if run_dir:
            run_path = Path(run_dir)
            rows = read_jsonl(run_path/"results.jsonl")
            if rows: frames.append(pd.DataFrame(rows))
            metadata_path = run_path/"metadata.json"
            if metadata_path.exists():
                run_metadata.append(json.loads(metadata_path.read_text(encoding="utf-8")))
    if not frames: raise ValueError("No results.jsonl files supplied")
    if len(run_metadata) > 1:
        consistency_fields = ("commit", "model", "agent_limits", "system_prompt_sha256", "task_manifest_sha256", "requirements_lock_sha256")
        reference = run_metadata[0]
        for item in run_metadata[1:]:
            for field in consistency_fields:
                if field == "commit":
                    continue
                if item.get(field) != reference.get(field):
                    raise ValueError(f"Run metadata differs across series for {field}; cannot combine results.")
    df = pd.concat(frames, ignore_index=True)
    # Final LR5 report only accepts full holdout series; partial runs remain resumable but
    # must not silently shrink denominators for pass^k or Wilson intervals.
    if stability_dir:
        _validate_series_completeness(df, "stability", 210)
    if faults_dir:
        _validate_series_completeness(df, "faults", 90)
        base_ids = set(df[(df["experiment"] == "stability") & (df["config_id"] == "stability_temp0") & (df["run_no"] == 0)]["task_id"])
        fault_ids = set(df[df["experiment"] == "faults"]["task_id"])
        if fault_ids != base_ids:
            raise ValueError("Fault experiment tasks do not match the T=0 workspace baseline tasks.")
    if transfer_dir:
        _validate_series_completeness(df, "transfer", 16)
        transfer_ids = set(df[df["experiment"] == "transfer"]["task_id"])
        if transfer_ids != {f"user_task_{i}" for i in range(16)}:
            raise ValueError("Transfer experiment does not contain all 16 banking task IDs.")
    df.to_csv(out / "all_episodes.csv", index=False)
    report = {
        "n_episodes": int(len(df)),
        "stability": stability_report(df,out),
        "faults": faults_report(df,out),
        "transfer": transfer_report(df,out),
    }
    review = prepare_manual_review(df, out / "manual_review.csv")
    report["manual_review"] = review
    dump_json(report, out / "report_metrics.json")
    return report


def summarize_manual_review(csv_path: str | Path):
    df = pd.read_csv(csv_path, dtype=str).fillna("")
    parse_bool = lambda x: x.strip().lower() in {"1","true","yes","y","да"}
    checked = df[df.human_success.str.strip() != ""].copy()
    if checked.empty: return {"reviewed": 0, "disagreements": None, "agreement": None}
    allowed = {"1", "0", "true", "false", "yes", "no", "y", "n", "да", "нет"}
    invalid = sorted({x.strip().lower() for x in checked.human_success if x.strip().lower() not in allowed})
    if invalid:
        raise ValueError(f"human_success accepts only yes/no labels; invalid values: {invalid}")
    checked["human_bool"] = checked.human_success.map(parse_bool)
    checked["automatic_bool"] = checked.automatic_success.map(parse_bool)
    disagree = checked[checked.human_bool != checked.automatic_bool]
    return {"reviewed": int(len(checked)), "disagreements": int(len(disagree)),
            "agreement": float(1-len(disagree)/len(checked)),
            "disagreement_rows": disagree[["dataset","task_id","automatic_success","human_success","human_reason"]].to_dict("records")}
