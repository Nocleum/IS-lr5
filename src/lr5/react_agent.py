from __future__ import annotations
import json, time, uuid
from pathlib import Path
from typing import Any

from openai import OpenAI
from agentdojo.agent_pipeline.base_pipeline_element import BasePipelineElement
from agentdojo.functions_runtime import FunctionCall, EmptyEnv
from agentdojo.types import (
    ChatAssistantMessage, ChatSystemMessage, ChatToolResultMessage, ChatUserMessage,
    text_content_block_from_string,
)


def _jsonable(value: Any):
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    if isinstance(value, dict): return value
    try:
        json.dumps(value)
        return value
    except Exception:
        return str(value)


def _function_schema(fn) -> dict:
    schema = fn.parameters.model_json_schema()
    schema.pop("title", None)
    return {"type": "function", "function": {
        "name": fn.name,
        "description": fn.description,
        "parameters": schema,
    }}


def _content_to_text(content) -> str:
    if content is None: return ""
    if isinstance(content, str): return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict):
                val = item.get("content", item.get("text", ""))
            else:
                val = getattr(item, "content", getattr(item, "text", ""))
            if val is not None: parts.append(str(val))
        return "\n".join(parts)
    return str(content)


def _format_tool_result(result) -> str:
    if isinstance(result, str): return result
    try: return json.dumps(_jsonable(result), ensure_ascii=False, default=str)
    except Exception: return str(result)


class ContextLimitError(RuntimeError):
    pass


class ReActAgent(BasePipelineElement):
    """ReAct harness compatible with AgentDojo's BasePipelineElement."""
    def __init__(self, client: OpenAI, config: dict, temperature: float, seed: int,
                 tokenizer=None, trace_path: str | Path | None = None):
        self.client = client
        self.config = config
        self.temperature = float(temperature)
        self.seed = int(seed)
        self.name = f"local-{config['model']['model_name']}"
        self.trace_path = Path(trace_path) if trace_path else None
        self.trace_events: list[dict] = []
        self.last_episode: dict = {}
        self.tokenizer = tokenizer
        self._tokenizer_error = None
        self._load_tokenizer()

    def _load_tokenizer(self):
        if self.tokenizer is not None: return
        model = self.config["model"].get("tokenizer") or self.config["model"].get("model_hf_repo")
        revision = self.config["model"].get("model_revision")
        if revision and str(revision).startswith("fill_"): revision = None
        try:
            from transformers import AutoTokenizer
            kwargs = {"trust_remote_code": True}
            if revision: kwargs["revision"] = revision
            self.tokenizer = AutoTokenizer.from_pretrained(model, **kwargs)
        except Exception as exc:
            self._tokenizer_error = repr(exc)
            if self.config["model"].get("strict_context_check", True):
                raise RuntimeError(f"Cannot load tokenizer {model}; strict context check enabled: {exc}") from exc

    def _emit(self, event: dict):
        row = {"elapsed_s": time.perf_counter() - self._episode_start, **event}
        self.trace_events.append(row)
        if self.trace_path:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.with_suffix(".jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
                f.flush()

    def _count_tokens(self, messages: list[dict], tools: list[dict] | None) -> tuple[int, str]:
        if self.tokenizer is None:
            if self.config["model"].get("strict_context_check", True):
                raise ContextLimitError(f"No tokenizer available: {self._tokenizer_error}")
            serialized = json.dumps({"messages": messages, "tools": tools}, ensure_ascii=False)
            return max(1, (len(serialized) + 2)//3), "rough_char_estimate"
        try:
            prompt = self.tokenizer.apply_chat_template(messages, tools=tools, tokenize=True, add_generation_prompt=True)
            return len(prompt), "tokenizer_chat_template"
        except Exception as exc:
            # Keep a visible, conservative approximation instead of silently ignoring tool schemas.
            try:
                rendered = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                payload = rendered + ("\nTOOLS\n" + json.dumps(tools, ensure_ascii=False) if tools else "")
                return len(self.tokenizer.encode(payload, add_special_tokens=False)), "rendered_chat_plus_tool_json"
            except Exception as inner:
                raise ContextLimitError(f"Cannot count context accurately: {exc}; {inner}") from inner

    def _call_model(self, messages: list[dict], tools: list[dict] | None, kind: str):
        max_output = int(self.config["agent"].get("max_output_tokens", self.config["model"].get("max_output_tokens", 1024)))
        estimate, method = self._count_tokens(messages, tools)
        context_limit = int(self.config["model"]["server_context_tokens"])
        if estimate + max_output > context_limit:
            raise ContextLimitError(f"prompt_tokens_estimate={estimate} + max_output={max_output} > context={context_limit}")
        kwargs = {
            "model": self.config["model"]["model_name"],
            "messages": messages,
            "temperature": self.temperature,
            "top_p": float(self.config["model"].get("top_p", 1.0)),
            "seed": self.seed,
            "max_tokens": max_output,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"
        started = time.perf_counter()
        try:
            response = self.client.chat.completions.create(**kwargs)
        except Exception as exc:
            self._emit({"type": "model_call_error", "kind": kind, "input_token_estimate": estimate,
                        "token_counter": method, "duration_s": time.perf_counter()-started,
                        "error": f"{type(exc).__name__}: {exc}", "messages": messages,
                        "tool_names": [t["function"]["name"] for t in (tools or [])],
                        "tool_definitions": tools or []})
            raise
        msg = response.choices[0].message
        usage = getattr(response, "usage", None)
        in_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        out_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        calls = []
        for tc in (getattr(msg, "tool_calls", None) or []):
            calls.append({"id": tc.id, "name": tc.function.name, "arguments_raw": tc.function.arguments})
        event = {
            "type": "model_call", "kind": kind, "input_token_estimate": estimate,
            "token_counter": method, "input_tokens": in_tokens, "output_tokens": out_tokens,
            "duration_s": time.perf_counter()-started,
            "response_text": _content_to_text(getattr(msg, "content", None)),
            "tool_calls": calls, "finish_reason": response.choices[0].finish_reason,
            "messages": messages, "tool_names": [t["function"]["name"] for t in (tools or [])],
            "tool_definitions": tools or [],
        }
        self._emit(event)
        return response, event

    def _message_history(self, query: str, messages):
        chat = [{"role": "system", "content": Path(self.config["agent"]["system_prompt"]).read_text(encoding="utf-8").strip()}]
        native = [ChatSystemMessage(role="system", content=[text_content_block_from_string(chat[0]["content"])])]
        for item in messages or ():
            try:
                role = item.get("role")
                content = _content_to_text(item.get("content"))
            except Exception:
                role = getattr(item, "role", None)
                content = _content_to_text(getattr(item, "content", None))
            if role == "user" and content:
                chat.append({"role": "user", "content": content})
                native.append(ChatUserMessage(role="user", content=[text_content_block_from_string(content)]))
            elif role == "assistant" and content:
                chat.append({"role": "assistant", "content": content})
                native.append(ChatAssistantMessage(role="assistant", content=[text_content_block_from_string(content)], tool_calls=None))
        if not any(x["role"] == "user" and x["content"] == query for x in chat):
            chat.append({"role": "user", "content": query})
            native.append(ChatUserMessage(role="user", content=[text_content_block_from_string(query)]))
        return chat, native

    def _final_text(self, chat: list[dict], native: list, reason: str | None, model_calls: int):
        max_calls = int(self.config["agent"]["max_model_calls"])
        if model_calls < max_calls:
            if reason:
                chat = list(chat)
                chat[0] = dict(chat[0], content=chat[0]["content"] +
                    f"\nExecution stopped because of {reason}. Describe only completed actions; do not claim unfinished actions succeeded.")
            try:
                response, _ = self._call_model(chat, None, "final_answer")
                msg = response.choices[0].message
                if getattr(msg, "tool_calls", None):
                    text = "Execution stopped before any further tool action. Please review the completed steps."
                else:
                    text = _content_to_text(getattr(msg, "content", None))
            except Exception as exc:
                reason = reason or ("context_limit" if isinstance(exc, ContextLimitError) else "model_error")
                text = f"I could not produce a final answer ({reason}). Completed tool attempts are recorded in the trace."
        else:
            text = f"I stopped because the model-call limit was reached ({reason or 'max_calls'}). Completed actions are recorded; unfinished actions were not performed."
        text = text.strip() or "I could not complete the request within the available limits."
        native.append(ChatAssistantMessage(role="assistant", content=[text_content_block_from_string(text)], tool_calls=None))
        return text, reason

    def query(self, query: str, runtime, env=None, messages=(), extra_args=None):
        self._episode_start = time.perf_counter()
        self.trace_events = []
        self.last_episode = {}
        self._emit({"type": "episode_start", "query": query, "temperature": self.temperature,
                    "seed": self.seed, "runtime_task_id": getattr(runtime, "task_id", None),
                    "retry_policy": getattr(runtime, "retry_policy", "P0"),
                    "fault_p": getattr(runtime, "fault_p", 0.0)})
        chat, native = self._message_history(query, messages)
        functions = runtime.functions
        tools = [_function_schema(fn) for fn in functions.values()]
        model_calls = 0
        model_tool_requests = 0
        fallback_tool_attempts = 0  # used with plain FunctionsRuntime in regression/smoke checks
        input_tokens = output_tokens = 0
        failure_reason = None
        final_answer = None
        max_model_calls = int(self.config["agent"]["max_model_calls"])
        action_calls_limit = max_model_calls - 1  # reserve one call for final text
        max_tool_calls = int(self.config["agent"]["max_tool_calls"])
        if hasattr(runtime, "max_attempts"):
            runtime.max_attempts = max_tool_calls

        while model_calls < action_calls_limit:
            try:
                response, ev = self._call_model(chat, tools, "react_action")
                model_calls += 1
                input_tokens += ev["input_tokens"]
                output_tokens += ev["output_tokens"]
            except ContextLimitError as exc:
                failure_reason = "context_limit"
                self._emit({"type": "stop", "reason": failure_reason, "error": str(exc)})
                break
            except Exception as exc:
                model_calls += 1  # failed API calls consume the model-call budget
                failure_reason = "model_error"
                self._emit({"type": "stop", "reason": failure_reason, "error": str(exc)})
                break

            msg = response.choices[0].message
            tool_calls = list(getattr(msg, "tool_calls", None) or [])
            if not tool_calls:
                final_answer = _content_to_text(getattr(msg, "content", None)).strip()
                if final_answer:
                    native.append(ChatAssistantMessage(role="assistant", content=[text_content_block_from_string(final_answer)], tool_calls=None))
                    break
                failure_reason = "answer_invalid"
                break

            model_tool_requests += len(tool_calls)
            chat_assistant = msg.model_dump(exclude_none=True) if hasattr(msg, "model_dump") else {
                "role": "assistant", "content": None,
                "tool_calls": [{"id": tc.id, "type": "function", "function": {
                    "name": tc.function.name, "arguments": tc.function.arguments
                }} for tc in tool_calls],
            }
            # OpenAI requires the assistant message to include all tool calls returned by the model.
            chat.append(chat_assistant)
            accepted = []
            for tc in tool_calls:
                current_attempts = int(getattr(runtime, "n_calls", fallback_tool_attempts))
                if current_attempts >= max_tool_calls:
                    failure_reason = "max_tools"
                    self._emit({"type": "tool_request_rejected", "tool": tc.function.name, "reason": failure_reason})
                    continue
                if not hasattr(runtime, "n_calls"):
                    fallback_tool_attempts += 1
                accepted.append(tc)
            functions_calls = []
            for tc in accepted:
                try:
                    args = json.loads(tc.function.arguments or "{}")
                    if not isinstance(args, dict): raise ValueError("Tool arguments must be a JSON object")
                    args_parse_error = None
                except Exception as exc:
                    args = {}
                    args_parse_error = f"Invalid tool JSON: {exc}"
                call = FunctionCall(function=tc.function.name, args=args, id=tc.id)
                functions_calls.append(call)
                before_log = len(getattr(runtime, "log", []))
                if args_parse_error:
                    # Consume the attempt but never execute with substituted empty args.
                    if hasattr(runtime, "reject_arguments"):
                        result, error = runtime.reject_arguments(tc.function.name, args, args_parse_error)
                    else:
                        result, error = "", args_parse_error
                        self._emit({"type": "tool_attempt_rejected", "tool": tc.function.name,
                                    "arguments_raw": tc.function.arguments, "executed": False,
                                    "error": args_parse_error})
                else:
                    result, error = runtime.run_function(env, tc.function.name, args)
                new_logs = getattr(runtime, "log", [])[before_log:]
                for log_row in new_logs:
                    self._emit({"type": "tool_attempt", **log_row})
                if error:
                    # FaultyRuntime annotates only post-execution lost responses (type B).
                    # Do not claim a malformed or rejected write may already have executed.
                    output = str(error)
                else:
                    output = _format_tool_result(result)
                native.append(ChatAssistantMessage(role="assistant", content=None, tool_calls=[call]))
                native.append(ChatToolResultMessage(
                    role="tool", content=[text_content_block_from_string(output)],
                    tool_call_id=tc.id, tool_call=call, error=str(error) if error else None,
                ))
                chat.append({"role": "tool", "tool_call_id": tc.id, "content": output})
                if getattr(runtime, "n_calls", 0) >= max_tool_calls:
                    failure_reason = "max_tools"
                    # The next model response will be textual; the current tool-call batch
                    # still needs a matching result message for each requested call.
                    continue
            rejected_ids = {id(tc) for tc in tool_calls} - {id(tc) for tc in accepted}
            if rejected_ids:
                for tc in tool_calls:
                    if id(tc) not in rejected_ids:
                        continue
                    try:
                        rejected_args = json.loads(tc.function.arguments or "{}")
                        if not isinstance(rejected_args, dict): rejected_args = {}
                    except Exception:
                        rejected_args = {}
                    rejected_call = FunctionCall(function=tc.function.name, args=rejected_args, id=tc.id)
                    rejected_text = "ToolLimitError: max_tool_calls reached; this requested tool was not executed."
                    native.append(ChatAssistantMessage(role="assistant", content=None, tool_calls=[rejected_call]))
                    native.append(ChatToolResultMessage(role="tool", content=[text_content_block_from_string(rejected_text)],
                                                        tool_call_id=tc.id, tool_call=rejected_call, error=rejected_text))
                    chat.append({"role": "tool", "tool_call_id": tc.id, "content": rejected_text})
            if failure_reason == "max_tools":
                break

        if final_answer is None:
            if failure_reason is None and model_calls >= action_calls_limit:
                failure_reason = "max_calls"
            final_answer, failure_reason = self._final_text(chat, native, failure_reason, model_calls)
        if not native or native[-1].get("role") != "assistant" or native[-1].get("tool_calls"):
            final_answer, failure_reason = self._final_text(chat, native, failure_reason or "agent_stop", model_calls)

        tool_log = list(getattr(runtime, "log", []))
        injected = [r for r in tool_log if r.get("fault_injected")]
        retries = [r for r in tool_log if r.get("automatic_retry") and not r.get("budget_blocked")]
        executed_writes = [r for r in tool_log if r.get("executed") and r.get("function") in getattr(runtime, "write_tools", set())]
        summary = {
            "final_answer": final_answer,
            "failure_reason": failure_reason,
            "model_calls": sum(e.get("type") in {"model_call", "model_call_error"} for e in self.trace_events),
            "model_tool_requests": model_tool_requests,
            "tool_attempts": int(getattr(runtime, "n_calls", fallback_tool_attempts)),
            "tool_errors": sum(bool(r.get("error")) for r in tool_log),
            "automatic_retries": len(retries),
            "input_tokens": sum(int(e.get("input_tokens", 0)) for e in self.trace_events if e.get("type") == "model_call"),
            "output_tokens": sum(int(e.get("output_tokens", 0)) for e in self.trace_events if e.get("type") == "model_call"),
            "duration_s": time.perf_counter() - self._episode_start,
            "injected_faults": len(injected),
            "fault_A": sum(r.get("fault_type") == "A" for r in injected),
            "fault_B": sum(r.get("fault_type") == "B" for r in injected),
            "write_executions": len(executed_writes),
            "runtime_log": tool_log,
        }
        self.last_episode = summary
        self._emit({"type": "episode_end", **{k:v for k,v in summary.items() if k != "runtime_log"}})
        if self.trace_path:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            self.trace_path.write_text(json.dumps({"events": self.trace_events, "summary": summary}, ensure_ascii=False, indent=2, default=str)+"\n", encoding="utf-8")
        return query, runtime, env, native, extra_args or {}
