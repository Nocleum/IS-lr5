from __future__ import annotations
import argparse, yaml
from functools import partial
from agentdojo.agent_pipeline.ground_truth_pipeline import GroundTruthPipeline
from agentdojo.functions_runtime import FunctionsRuntime
from agentdojo.task_suite.load_suites import get_suites
from src.lr5.fault_runtime import FaultyRuntime


def main():
    p = argparse.ArgumentParser(description="Verify fault_p=0 runtime transparency on workspace ground-truth episodes")
    p.add_argument("--expected", type=int, default=36)
    p.add_argument("--skip-expected-count-check", action="store_true")
    a = p.parse_args()
    suite = get_suites("v1.2.2")["workspace"]
    cfg = yaml.safe_load(open("configs/write_tools.yaml", encoding="utf-8"))
    write_tools = set(cfg["workspace"])
    base_pass = wrapped_pass = 0
    mismatches = []
    for i in range(40):
        task_id = f"user_task_{i}"
        task = suite.get_user_task_by_id(task_id)
        baseline, _ = suite.run_task_with_pipeline(
            GroundTruthPipeline(task), task, None, {}, runtime_class=FunctionsRuntime
        )
        wrapped_cls = partial(FaultyRuntime, task_id=f"workspace:{task_id}", fault_p=0.0,
                              write_tools=write_tools, retry_policy="P0", max_retries=2, max_attempts=15)
        wrapped, _ = suite.run_task_with_pipeline(
            GroundTruthPipeline(task), task, None, {}, runtime_class=wrapped_cls
        )
        base_pass += bool(baseline); wrapped_pass += bool(wrapped)
        if bool(baseline) != bool(wrapped): mismatches.append(task_id)
        print(f"{task_id}: baseline={bool(baseline)} wrapped={bool(wrapped)}")
    print(f"Baseline {base_pass}/40; fault_p=0 wrapper {wrapped_pass}/40; mismatches={mismatches}")
    if mismatches:
        raise SystemExit("fault_p=0 changed observable AgentDojo utility results")
    if not a.skip_expected_count_check and base_pass != a.expected:
        raise SystemExit(f"Ground-truth sanity count is {base_pass}/40, expected {a.expected}/40 per course specification")

if __name__ == "__main__": main()
