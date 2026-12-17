import json
import sys
from pathlib import Path

from src.lr4.trace import EpisodeTrace


class FakeSpan:
    def __init__(self, name, span_type, parent):
        self.name = name
        self.span_type = span_type
        self.parent = parent
        self.children = []
        self.inputs = None
        self.outputs = None
        self.attributes = {}
        if parent is not None:
            parent.children.append(self)

    def set_inputs(self, value):
        self.inputs = value

    def set_outputs(self, value):
        self.outputs = value

    def set_attributes(self, value):
        self.attributes.update(value)


class FakeSpanContext:
    def __init__(self, name, span_type, stack, roots):
        self.stack = stack
        parent = stack[-1] if stack else None
        self.span = FakeSpan(name, span_type, parent)
        if parent is None:
            roots.append(self.span)

    def __enter__(self):
        self.stack.append(self.span)
        return self.span

    def __exit__(self, exc_type, exc_value, traceback):
        assert self.stack[-1] is self.span
        self.stack.pop()
        return False


def test_episode_events_are_children_of_one_mlflow_root(tmp_path, monkeypatch):
    stack = []
    roots = []

    class FakeMlflow:
        @staticmethod
        def start_span(name="span", span_type="UNKNOWN"):
            return FakeSpanContext(name, span_type, stack, roots)

    monkeypatch.setitem(sys.modules, "mlflow", FakeMlflow)

    trace_path = tmp_path / "episode.json"
    trace = EpisodeTrace(trace_path, "workspace__task_1__run_0", "react")
    trace.add({"type": "episode_start", "query": "find something", "model": "test-model"})
    trace.add({
        "type": "model_call",
        "kind": "react_action",
        "input_messages": [{"role": "user", "content": "find something"}],
        "response_text": "",
        "tool_calls": [{"name": "search", "arguments": "{}"}],
    })
    trace.add({
        "type": "tool_call",
        "tool": "search",
        "arguments": {},
        "result": "found",
        "error": None,
    })
    trace.add({
        "type": "fault_runtime_summary",
        "policy": "P2",
        "fault_p": 0.2,
        "calls": [],
    })
    trace.finish({"final_answer": "done", "failure_reason": None})

    assert len(roots) == 1
    root = roots[0]
    assert root.name == "workspace__task_1__run_0"
    assert root.span_type == "AGENT"
    assert [span.span_type for span in root.children] == ["CHAIN", "CHAIN", "LLM", "TOOL", "TOOL"]
    assert all(span.parent is root for span in root.children)
    assert root.outputs["final_answer"] == "done"
    assert not stack  # root context is closed by finish()

    saved = json.loads(trace_path.read_text(encoding="utf-8"))
    assert saved["summary"]["final_answer"] == "done"
    assert any(event["type"] == "fault_runtime_summary" for event in saved["events"])
