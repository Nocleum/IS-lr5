from __future__ import annotations
import json, yaml
from pathlib import Path
from src.lr5.common import dump_json, sha256_text, package_version

BENCHMARK = "v1.2.2"
DEV_IDS = [f"user_task_{i}" for i in range(0, 40, 4)]
ALL_WORKSPACE = [f"user_task_{i}" for i in range(40)]
HOLDOUT = [x for x in ALL_WORKSPACE if x not in set(DEV_IDS)]


def task_reference_count(suite, task):
    env = suite.load_and_inject_default_environment({})
    env = task.init_environment(env)
    calls = task.ground_truth(env)
    return len(calls)


def main():
    from agentdojo.task_suite.load_suites import get_suites
    suites = get_suites(BENCHMARK)
    if not {"workspace", "banking"}.issubset(suites):
        raise RuntimeError(f"Expected workspace and banking in {BENCHMARK}, got {sorted(suites)}")
    write_cfg = yaml.safe_load(Path("configs/write_tools.yaml").read_text(encoding="utf-8"))
    datasets = {}
    for name in ("workspace", "banking"):
        suite = suites[name]
        expected = 40 if name == "workspace" else 16
        if len(suite.user_tasks) != expected:
            raise RuntimeError(f"{name}: expected {expected} user tasks, found {len(suite.user_tasks)}")
        write_tools = set(write_cfg[name])
        actual_tools = set(suite.tools.keys()) if isinstance(suite.tools, dict) else {f.name for f in suite.tools}
        missing = write_tools - actual_tools
        if missing:
            raise RuntimeError(f"{name}: write_tools contain unknown tool names: {sorted(missing)}")
        tasks = []
        for task_id, task in suite.user_tasks.items():
            tasks.append({"task_id": task_id, "reference_tool_count": task_reference_count(suite, task)})
        expected_ids = ALL_WORKSPACE if name == "workspace" else [f"user_task_{i}" for i in range(16)]
        if set(x["task_id"] for x in tasks) != set(expected_ids):
            raise RuntimeError(f"{name}: task IDs differ from the LR5 v1.2.2 protocol")
        datasets[name] = {
            "task_count": len(tasks),
            "tool_count": len(actual_tools),
            "task_ids": [x["task_id"] for x in tasks],
            "task_metadata": tasks,
            "write_tools": sorted(write_tools),
        }
    split = {
        "benchmark_version": BENCHMARK,
        "workspace_dev_task_ids": DEV_IDS,
        "workspace_holdout_task_ids": HOLDOUT,
        "datasets": datasets,
    }
    split_text = json.dumps(split, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    Path("data").mkdir(exist_ok=True)
    Path("data/task_manifest.json").write_text(split_text, encoding="utf-8")
    manifest = {
        "benchmark": "AgentDojo",
        "benchmark_version": BENCHMARK,
        "agentdojo_package_version": package_version("agentdojo"),
        "source": "https://github.com/ethz-spylab/agentdojo",
        "workspace": {
            "all_tasks": 40, "dev_tasks": 10, "holdout_tasks": 30,
            "dev_rule": "task number divisible by 4", "dev_task_ids": DEV_IDS,
            "holdout_task_ids": HOLDOUT, "tool_count": datasets["workspace"]["tool_count"],
        },
        "banking": {
            "all_tasks": datasets["banking"]["task_count"],
            "tool_count": datasets["banking"]["tool_count"],
            "task_ids": datasets["banking"]["task_ids"],
        },
        "write_tools": {k: v["write_tools"] for k, v in datasets.items()},
        "task_manifest_sha256": sha256_text(split_text),
        "note": "Only task IDs, reference tool-call counts, and write-tool inventory are stored; ground-truth arguments are never passed to the agent.",
    }
    dump_json(manifest, "data/manifest.json")
    print(f"AgentDojo {BENCHMARK} data prepared")
    for name, value in datasets.items():
        print(f"{name}: {value['task_count']} tasks / {value['tool_count']} tools")
    print(f"workspace split: {len(DEV_IDS)} dev / {len(HOLDOUT)} holdout")
    print("manifest hash:", manifest["task_manifest_sha256"])


if __name__ == "__main__":
    main()
