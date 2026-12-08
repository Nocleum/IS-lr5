from __future__ import annotations
import os, yaml
from openai import OpenAI
from agentdojo.task_suite.load_suites import get_suites
from src.lr5.react_agent import _function_schema


def main():
    cfg = yaml.safe_load(open("configs/agent.yaml", encoding="utf-8"))
    m = cfg["model"]
    key = os.getenv(m.get("api_key_env", "OPENAI_API_KEY"), m.get("api_key_default", "none"))
    client = OpenAI(base_url=m["endpoint"], api_key=key, timeout=120)
    suite = get_suites(cfg["benchmark_version"])["workspace"]
    functions = suite.tools
    fn_map = functions if isinstance(functions, dict) else {f.name:f for f in functions}
    target = "get_current_day"
    if target not in fn_map:
        raise SystemExit(f"Tool {target} missing from workspace")
    response = client.chat.completions.create(
        model=m["model_name"],
        messages=[{"role":"system","content":"Call the supplied function, do not answer in prose."},
                  {"role":"user","content":"What is the current simulated day?"}],
        tools=[_function_schema(fn_map[target])],
        tool_choice={"type":"function","function":{"name":target}},
        temperature=0.0, max_tokens=128,
    )
    calls = getattr(response.choices[0].message, "tool_calls", None)
    if not calls:
        raise SystemExit(f"Endpoint did not return structured tool_calls: {response.choices[0].message.content!r}")
    print("OK: structured tool calling", calls[0].function.name, calls[0].function.arguments)
    client.close()

if __name__ == "__main__": main()
