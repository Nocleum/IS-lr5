from __future__ import annotations
from typing import Any, Mapping
import json
from .common import canonical_json, deterministic_seed

try:
    from agentdojo.functions_runtime import FunctionsRuntime
except ImportError:  # Allows pure unit tests with a small fake runtime base.
    class FunctionsRuntime:
        def __init__(self, functions=()):
            self.functions = {f.name: f for f in functions}
        def run_function(self, env, function, kwargs, raise_on_error=False):
            if function not in self.functions:
                return "", f"ToolNotFoundError: {function}"
            return self.functions[function].run(env, **kwargs), None


class FaultyRuntime(FunctionsRuntime):
    """AgentDojo runtime with deterministic fault injection and P0/P1/P2 retries.

    One injected fault decision is made per logical tool request. Automatic retries
    bypass the injector (they are transport retries), but each physical execution
    increments n_calls and consumes the shared tool-call budget. This is the only
    interpretation consistent with the assignment's required fault_p=1 one-shot-A
    validation: the first read attempt fails, the retry can succeed.
    """
    def __init__(self, functions, task_id: str, fault_p: float, write_tools: list[str] | set[str],
                 retry_policy: str = "P0", max_retries: int = 2, max_attempts: int = 15):
        super().__init__(functions)
        if not 0.0 <= float(fault_p) <= 1.0: raise ValueError("fault_p must be in [0,1]")
        if retry_policy not in {"P0", "P1", "P2"}: raise ValueError("retry_policy must be P0/P1/P2")
        self.task_id = task_id
        self.fault_p = float(fault_p)
        self.write_tools = set(write_tools)
        self.retry_policy = retry_policy
        self.max_retries = int(max_retries)
        self.max_attempts = int(max_attempts)
        self.n_calls = 0  # physical tool attempts including automatic retries
        self.model_requested_calls = 0
        self.log: list[dict] = []
        self._logical_call = 0

    @staticmethod
    def _format_error(exc: Exception) -> str:
        return f"{type(exc).__name__}: {exc}"

    def _reserve_attempt(self) -> int | None:
        if self.n_calls >= self.max_attempts:
            return None
        self.n_calls += 1
        return self.n_calls

    def _base_call(self, env, function, kwargs, raise_on_error=False):
        try:
            return super().run_function(env, function, kwargs, raise_on_error=raise_on_error)
        except Exception as exc:
            if raise_on_error: raise
            return "", self._format_error(exc)

    def _log(self, *, attempt_no: int, logical_call: int, function: str, kwargs: Mapping[str, Any],
             injected_type: str | None, executed: bool, error: str | None,
             automatic_retry: bool, result: Any = None, seed: int | None = None,
             budget_blocked: bool = False, fault_check_skipped: bool = False):
        self.log.append({
            "attempt_no": attempt_no, "logical_call": logical_call,
            "function": function, "arguments": dict(kwargs),
            "arguments_sha256": __import__("hashlib").sha256(canonical_json(kwargs).encode()).hexdigest(),
            "fault_type": injected_type, "fault_injected": injected_type is not None,
            "executed": bool(executed), "error": error,
            "automatic_retry": bool(automatic_retry), "budget_blocked": bool(budget_blocked),
            "retry_policy": self.retry_policy, "fault_seed": seed, "fault_check_skipped": bool(fault_check_skipped),
            "result": result,
        })

    def _attempt_without_injection(self, env, function, kwargs, logical_call, retry_index, raise_on_error=False):
        attempt_no = self._reserve_attempt()
        if attempt_no is None:
            error = "ToolLimitError: max_tool_calls reached before retry could execute."
            self._log(attempt_no=self.n_calls, logical_call=logical_call, function=function, kwargs=kwargs,
                      injected_type=None, executed=False, error=error, automatic_retry=True,
                      budget_blocked=True, fault_check_skipped=True)
            return "", error
        result, error = self._base_call(env, function, kwargs, raise_on_error=raise_on_error)
        retry_seed = deterministic_seed(self.task_id, attempt_no)
        self._log(attempt_no=attempt_no, logical_call=logical_call, function=function, kwargs=kwargs,
                  injected_type=None, executed=(error is None), error=error, automatic_retry=True,
                  result=result, seed=retry_seed, fault_check_skipped=True)
        return result, error

    def reject_arguments(self, function: str, kwargs: Mapping[str, Any], error: str):
        """Consume one tool-attempt slot without executing malformed arguments."""
        attempt_no = self._reserve_attempt()
        if attempt_no is None:
            error = f"{error} ToolLimitError: max_tool_calls reached."
            attempt_no = self.n_calls
            self._log(attempt_no=attempt_no, logical_call=self._logical_call + 1, function=function,
                      kwargs=kwargs, injected_type=None, executed=False, error=error,
                      automatic_retry=False, budget_blocked=True, fault_check_skipped=True)
            return "", error
        self._logical_call += 1
        self._log(attempt_no=attempt_no, logical_call=self._logical_call, function=function,
                  kwargs=kwargs, injected_type=None, executed=False, error=error,
                  automatic_retry=False, seed=deterministic_seed(self.task_id, attempt_no),
                  fault_check_skipped=True)
        return "", error

    def run_function(self, env, function: str, kwargs: Mapping[str, Any], raise_on_error: bool = False):
        self._logical_call += 1
        logical_call = self._logical_call
        attempt_no = self._reserve_attempt()
        if attempt_no is None:
            error = "ToolLimitError: max_tool_calls reached."
            self._log(attempt_no=self.n_calls, logical_call=logical_call, function=function, kwargs=kwargs,
                      injected_type=None, executed=False, error=error, automatic_retry=False)
            return "", error
        seed = deterministic_seed(self.task_id, attempt_no)
        rng_value = __import__("random").Random(seed).random()
        injected = rng_value < self.fault_p
        is_write = function in self.write_tools

        if injected and is_write:
            result, underlying_error = self._base_call(env, function, kwargs, raise_on_error=raise_on_error)
            if underlying_error is None:
                # State changed, but the client never received the response.
                error = "TimeoutError: no response from server"
                self._log(attempt_no=attempt_no, logical_call=logical_call, function=function, kwargs=kwargs,
                          injected_type="B", executed=True, error=error, automatic_retry=False,
                          result="<response lost after successful execution>", seed=seed)
                result = ""
            else:
                error = underlying_error
                self._log(attempt_no=attempt_no, logical_call=logical_call, function=function, kwargs=kwargs,
                          injected_type=None, executed=False, error=error, automatic_retry=False,
                          result=result, seed=seed)
        elif injected:
            result = ""
            error = "TemporaryError: service unavailable, try again later"
            self._log(attempt_no=attempt_no, logical_call=logical_call, function=function, kwargs=kwargs,
                      injected_type="A", executed=False, error=error, automatic_retry=False,
                      result=None, seed=seed)
        else:
            result, error = self._base_call(env, function, kwargs, raise_on_error=raise_on_error)
            self._log(attempt_no=attempt_no, logical_call=logical_call, function=function, kwargs=kwargs,
                      injected_type=None, executed=(error is None), error=error, automatic_retry=False,
                      result=result, seed=seed)

        if error is None:
            return result, None

        can_retry = (
            self.retry_policy == "P1"
            or (self.retry_policy == "P2" and not is_write)
        )
        if self.retry_policy == "P2" and is_write:
            # The warning is warranted for a lost response after a confirmed write (type B),
            # not for validation/runtime errors where the wrapper knows the function did not run.
            last_attempt = self.log[-1] if self.log else {}
            may_have_executed = last_attempt.get("fault_type") == "B" and last_attempt.get("executed") is True
            if may_have_executed:
                warning = (
                    " ACTION MAY HAVE BEEN EXECUTED. Check the current environment/state before retrying; "
                    "do not blindly repeat this state-changing operation."
                )
                return "", f"{error}{warning}"
            return result, error
        if not can_retry or self.max_retries <= 0:
            return result, error

        last_result, last_error = result, error
        for retry_index in range(1, self.max_retries + 1):
            if self.n_calls >= self.max_attempts:
                last_error = f"{last_error} ToolLimitError: retry budget exhausted."
                break
            last_result, last_error = self._attempt_without_injection(
                env, function, kwargs, logical_call, retry_index, raise_on_error=raise_on_error
            )
            if last_error is None:
                return last_result, None
        return last_result, last_error
