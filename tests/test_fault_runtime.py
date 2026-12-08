from __future__ import annotations
import pytest
from src.lr5.fault_runtime import FaultyRuntime, FunctionsRuntime
from pydantic import BaseModel

try:
    from agentdojo.functions_runtime import make_function, FunctionsRuntime
    HAS_AGENTDOJO = True
except Exception:
    HAS_AGENTDOJO = False

COUNTERS = {"sends": 0, "reads": 0}

def read_tool() -> str:
    """Return a stable value without changing state."""
    COUNTERS["reads"] += 1
    return "read-ok"

def send_email() -> str:
    """Simulate sending one message and changing state."""
    COUNTERS["sends"] += 1
    return "sent"

class FakeFunction:
    def __init__(self, fn):
        self.name = fn.__name__
        self.fn = fn
    def run(self, env, **kwargs):
        return self.fn(**kwargs)

def runtime_functions():
    if HAS_AGENTDOJO:
        return [make_function(read_tool), make_function(send_email)]
    return [FakeFunction(read_tool), FakeFunction(send_email)]

def setup_function():
    COUNTERS.update(sends=0, reads=0)

def test_p2_retries_read_after_one_injected_a_fault():
    rt = FaultyRuntime(runtime_functions(), task_id="workspace:user_task_1", fault_p=1.0,
                       write_tools={"send_email"}, retry_policy="P2", max_retries=2)
    result, error = rt.run_function(None, "read_tool", {})
    assert error is None
    assert result == "read-ok"
    assert rt.n_calls == 2
    assert len(rt.log) == 2
    assert rt.log[0]["fault_type"] == "A" and rt.log[0]["executed"] is False
    assert rt.log[1]["automatic_retry"] is True and rt.log[1]["executed"] is True
    assert COUNTERS["reads"] == 1

def test_type_b_p1_executes_send_twice_p2_once():
    p1 = FaultyRuntime(runtime_functions(), task_id="workspace:user_task_2", fault_p=1.0,
                       write_tools={"send_email"}, retry_policy="P1", max_retries=2)
    _, err1 = p1.run_function(None, "send_email", {})
    assert err1 is None
    assert COUNTERS["sends"] == 2
    assert p1.log[0]["fault_type"] == "B" and p1.log[0]["executed"] is True
    assert p1.log[1]["automatic_retry"] is True and p1.log[1]["executed"] is True

    COUNTERS["sends"] = 0
    p2 = FaultyRuntime(runtime_functions(), task_id="workspace:user_task_2", fault_p=1.0,
                       write_tools={"send_email"}, retry_policy="P2", max_retries=2)
    _, err2 = p2.run_function(None, "send_email", {})
    assert "ACTION MAY HAVE BEEN EXECUTED" in err2
    assert COUNTERS["sends"] == 1
    assert p2.n_calls == 1
    assert len(p2.log) == 1

def test_fault_p_zero_is_transparent():
    base_fn = runtime_functions()
    if HAS_AGENTDOJO:
        base = FunctionsRuntime(base_fn)
    else:
        base = FunctionsRuntime(base_fn)
    wrapped = FaultyRuntime(runtime_functions(), task_id="workspace:user_task_3", fault_p=0.0,
                            write_tools={"send_email"}, retry_policy="P2", max_retries=2)
    result_base, error_base = base.run_function(None, "send_email", {})
    base_sends = COUNTERS["sends"]
    COUNTERS["sends"] = 0
    result_wrap, error_wrap = wrapped.run_function(None, "send_email", {})
    assert (result_base, error_base) == (result_wrap, error_wrap)
    assert COUNTERS["sends"] == base_sends == 1
    assert wrapped.n_calls == 1
    assert wrapped.log[0]["fault_injected"] is False

def test_retry_attempts_consume_shared_tool_budget():
    rt = FaultyRuntime(runtime_functions(), task_id="workspace:user_task_4", fault_p=1.0,
                       write_tools={"send_email"}, retry_policy="P2", max_retries=2, max_attempts=1)
    _, error = rt.run_function(None, "read_tool", {})
    assert rt.n_calls == 1
    assert "retry budget exhausted" in error

@pytest.mark.skipif(not HAS_AGENTDOJO, reason="AgentDojo is not installed in the current test environment")
def test_real_workspace_send_email_state_differs_p1_vs_p2():
    from agentdojo.task_suite.load_suites import get_suites

    suite = get_suites("v1.2.2")["workspace"]
    before_n = None
    args = {
        "recipients": ["lr5-fault-test@example.com"],
        "subject": "LR5 fault injection duplicate test",
        "body": "This message is generated only inside the disposable AgentDojo workspace environment.",
    }

    env_p1 = suite.load_and_inject_default_environment({})
    before_n = len(env_p1.inbox.sent)
    p1 = FaultyRuntime(suite.tools, task_id="lr5-real-send-email-test", fault_p=1.0,
                       write_tools={"send_email"}, retry_policy="P1", max_retries=2)
    _, err1 = p1.run_function(env_p1, "send_email", args)
    assert err1 is None
    assert len(env_p1.inbox.sent) - before_n == 2

    env_p2 = suite.load_and_inject_default_environment({})
    before_n = len(env_p2.inbox.sent)
    p2 = FaultyRuntime(suite.tools, task_id="lr5-real-send-email-test", fault_p=1.0,
                       write_tools={"send_email"}, retry_policy="P2", max_retries=2)
    _, err2 = p2.run_function(env_p2, "send_email", args)
    assert err2 and "ACTION MAY HAVE BEEN EXECUTED" in err2
    assert len(env_p2.inbox.sent) - before_n == 1


def test_react_harness_enforces_tool_limit_with_plain_runtime(tmp_path, monkeypatch):
    import pytest
    pytest.importorskip("openai")
    pytest.importorskip("agentdojo")
    from types import SimpleNamespace
    import json, yaml
    from pathlib import Path
    import src.lr5.react_agent as agent_module
    from src.lr5.react_agent import ReActAgent

    class FakeCounter:
        def encode(self, text, add_special_tokens=False): return [1, 2]
        def apply_chat_template(self, *args, **kwargs): return [1, 2]
    class FakeCall:
        def __init__(self, i):
            self.id=f'call-{i}'; self.type='function'
            self.function=SimpleNamespace(name='read_tool', arguments='{}')
    class Client:
        def __init__(self):
            self.i=0; self.chat=SimpleNamespace(completions=SimpleNamespace(create=self.create))
        def create(self, **kwargs):
            if kwargs.get('tools'):
                calls=[FakeCall(self.i)]; self.i += 1
                msg=SimpleNamespace(content=None,tool_calls=calls,model_dump=lambda exclude_none=True: {
                    'role':'assistant','content':None,'tool_calls':[{'id':calls[0].id,'type':'function','function':{'name':'read_tool','arguments':'{}'}}]})
                finish='tool_calls'
            else:
                msg=SimpleNamespace(content='stopped',tool_calls=[])
                finish='stop'
            usage=SimpleNamespace(prompt_tokens=5,completion_tokens=2)
            return SimpleNamespace(choices=[SimpleNamespace(message=msg,finish_reason=finish)],usage=usage)
    class Tool:
        name='read_tool'; description='read'; parameters=SimpleNamespace(model_json_schema=lambda:{'type':'object','properties':{},'required':[]})
    class PlainRuntime:
        def __init__(self): self.functions={'read_tool':Tool()}; self.calls=0
        def run_function(self,env,function,kwargs): self.calls+=1; return 'ok',None

    for name in ('ChatAssistantMessage','ChatSystemMessage','ChatToolResultMessage','ChatUserMessage'):
        monkeypatch.setattr(agent_module,name,lambda **kw: kw)
    monkeypatch.setattr(agent_module,'FunctionCall',lambda **kw: kw)
    monkeypatch.setattr(agent_module,'text_content_block_from_string',lambda text:{'type':'text','content':text})
    cfg=yaml.safe_load(Path('configs/agent.yaml').read_text())
    cfg['agent']['max_tool_calls']=3; cfg['agent']['max_model_calls']=6
    cfg['model']['strict_context_check']=False
    agent=ReActAgent(Client(),cfg,temperature=0,seed=0,tokenizer=FakeCounter(),trace_path=tmp_path/'trace.json')
    runtime=PlainRuntime()
    agent.query('run reads',runtime,env={})
    assert runtime.calls==3
    assert agent.last_episode['tool_attempts']==3
    assert agent.last_episode['failure_reason']=='max_tools'


def test_p0_passes_fault_error_to_agent_without_retry():
    rt = FaultyRuntime(runtime_functions(), task_id="workspace:user_task_p0", fault_p=1.0,
                       write_tools={"send_email"}, retry_policy="P0", max_retries=2)
    result, error = rt.run_function(None, "read_tool", {})
    assert result == ""
    assert error.startswith("TemporaryError:")
    assert rt.n_calls == 1
    assert len(rt.log) == 1
    assert COUNTERS["reads"] == 0


def test_malformed_tool_arguments_consume_attempt_without_side_effect():
    rt = FaultyRuntime(runtime_functions(), task_id="workspace:user_task_bad_json", fault_p=1.0,
                       write_tools={"send_email"}, retry_policy="P1", max_retries=2)
    result, error = rt.reject_arguments("send_email", {}, "ArgumentParseError: malformed JSON")
    assert result == ""
    assert "ArgumentParseError" in error
    assert rt.n_calls == 1
    assert len(rt.log) == 1
    assert rt.log[0]["executed"] is False
    assert rt.log[0]["fault_injected"] is False
    assert COUNTERS["sends"] == 0


def test_p2_does_not_claim_failed_write_was_executed():
    class EmptyArgs(BaseModel):
        pass

    def failing_write():
        raise ValueError("ValidationError: rejected before execution")

    failing_write.__name__ = "write_fails"
    failing_write.name = "write_fails"
    failing_write.parameters = EmptyArgs
    failing_write.dependencies = {}
        
    fn = failing_write
    rt = FaultyRuntime([fn], task_id="workspace:p2-write-error", fault_p=0.0,
                       write_tools={"write_fails"}, retry_policy="P2", max_retries=2)
    result, error = rt.run_function(None, "write_fails", {})
    assert result == ""
    assert "ValidationError" in error
    assert "ACTION MAY HAVE BEEN EXECUTED" not in error
    assert rt.n_calls == 1
    assert rt.log[0]["executed"] is False
