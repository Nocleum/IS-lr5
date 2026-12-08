from __future__ import annotations
import argparse, json, os, yaml
from pathlib import Path
from functools import partial
from openai import OpenAI
from transformers import AutoTokenizer
from agentdojo.task_suite.load_suites import get_suites
from agentdojo.functions_runtime import FunctionsRuntime
from src.lr5.fault_runtime import FaultyRuntime
from src.lr5.react_agent import ReActAgent
from src.lr5.common import append_jsonl, resolve_hf_revision


def main():
    p = argparse.ArgumentParser(description="Compare LR4 ReAct outcomes with FunctionsRuntime vs fault_p=0 wrapper")
    p.add_argument("--expected", type=int, default=36)
    p.add_argument("--max-tasks", type=int, default=40, help="Use fewer tasks for a smoke test; final check uses 40")
    a = p.parse_args()
    cfg = yaml.safe_load(Path("configs/agent.yaml").read_text(encoding="utf-8"))
    model = cfg["model"]
    revision = model.get("model_revision")
    if not revision or str(revision).startswith("fill_"):
        revision = resolve_hf_revision(model["model_hf_repo"])
    if not revision:
        raise SystemExit("Set model.model_revision to the exact cached Hugging Face commit SHA first")
    tokenizer = AutoTokenizer.from_pretrained(model["tokenizer"], revision=revision, trust_remote_code=True)
    api_key = os.getenv(model.get("api_key_env", "OPENAI_API_KEY"), model.get("api_key_default", "none"))
    client = OpenAI(base_url=model["endpoint"], api_key=api_key, timeout=1800, max_retries=0)
    suite = get_suites(cfg["benchmark_version"])["workspace"]
    write_cfg = yaml.safe_load(Path("configs/write_tools.yaml").read_text(encoding="utf-8"))
    write_tools = set(write_cfg["workspace"])
    out = Path("runs/fault0_agent_regression")
    out.mkdir(parents=True, exist_ok=True)
    results = out / "results.jsonl"
    results.write_text("", encoding="utf-8")
    baseline_pass = wrapped_pass = 0
    mismatch = []
    try:
        for task_id, task in list(suite.user_tasks.items())[:a.max_tasks]:
            outcomes = {}
            for label, runtime_cls in [
                ("base", FunctionsRuntime),
                ("fault_p0", partial(FaultyRuntime, task_id=task_id, fault_p=0.0,
                                     write_tools=write_tools, retry_policy="P0", max_retries=2, max_attempts=15)),
            ]:
                trace = out / "traces" / task_id / f"{label}.json"
                agent = ReActAgent(client, cfg, temperature=0.0, seed=0,
                                   tokenizer=tokenizer, trace_path=trace)
                ok, _ = suite.run_task_with_pipeline(agent, task, None, {}, runtime_class=runtime_cls)
                outcomes[label] = bool(ok)
                append_jsonl(results, {"task_id": task_id, "runtime": label, "success": bool(ok),
                                       "failure_reason": agent.last_episode.get("failure_reason"),
                                       "model_calls": agent.last_episode.get("model_calls", 0),
                                       "tool_attempts": agent.last_episode.get("tool_attempts", 0),
                                       "trace_path": str(trace)})
            baseline_pass += outcomes["base"]
            wrapped_pass += outcomes["fault_p0"]
            if outcomes["base"] != outcomes["fault_p0"]:
                mismatch.append(task_id)
            print(f"{task_id}: base={outcomes['base']} fault_p0={outcomes['fault_p0']}")
    finally:
        client.close()
    n = min(a.max_tasks, len(suite.user_tasks))
    print(f"LR4 ReAct: base={baseline_pass}/{n}, fault_p0={wrapped_pass}/{n}, mismatches={mismatch}")
    if mismatch:
        raise SystemExit("fault_p=0 changed ReAct agent outcomes")
    if n == 40 and baseline_pass != a.expected:
        raise SystemExit(f"Expected LR4 baseline {a.expected}/40, observed {baseline_pass}/40")

if __name__ == "__main__":
    main()
