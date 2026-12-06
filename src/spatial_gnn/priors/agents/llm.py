"""
LLM access through the call ledger and budget.

``LLM.complete`` takes plain-dict messages/tools (Chat-Completions-like format; the backend\ntranslates to the Responses API) and
returns a plain dict ``{"message": {...}, "usage": {...}, "finish_reason": str}`` so
that every response can be stored in, and replayed from, the ledger.
"""
from __future__ import annotations

import json

from spatial_gnn.priors.agents.ledger import Budget, Ledger


class OpenAIBackend:
    """
    Calls the OpenAI Responses API (Chat Completions does not allow function tools together
    with reasoning on current reasoning models). Reads OPENAI_API_KEY from the environment.

    The pipeline speaks a Chat-Completions-like dict format; this backend translates it.
    Assistant messages carry the raw Responses output items in "_items" (including encrypted
    reasoning), which are sent back verbatim on the next turn, statelessly (store=False).
    """

    def __init__(self, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI()
        self.client = client

    @staticmethod
    def to_responses_request(request):
        items = []
        for m in request["messages"]:
            if m["role"] == "assistant" and m.get("_items"):
                items.extend(m["_items"])
            elif m["role"] == "tool":
                items.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
            else:
                items.append({"role": m["role"], "content": m.get("content") or ""})
        out = {"model": request["model"], "input": items, "store": False,
               "include": ["reasoning.encrypted_content"],
               "max_output_tokens": request["max_completion_tokens"]}
        if request.get("tools"):
            out["tools"] = [{"type": "function", **t["function"]} for t in request["tools"]]
        if request.get("response_format"):
            js = request["response_format"]["json_schema"]
            out["text"] = {"format": {"type": "json_schema", "name": js["name"], "schema": js["schema"],
                                      "strict": js.get("strict", True)}}
        if request.get("tool_choice"):
            out["tool_choice"] = request["tool_choice"]
        if request.get("reasoning_effort"):
            out["reasoning"] = {"effort": request["reasoning_effort"]}
        return out

    def __call__(self, request):
        resp = self.client.responses.create(**self.to_responses_request(request))
        raw_items = [it.model_dump(mode="json", exclude_none=True, by_alias=True) for it in resp.output]
        message = {"role": "assistant", "content": None, "_items": raw_items}
        texts, calls, refusal = [], [], None
        for it in resp.output:
            if it.type == "function_call":
                calls.append({"id": it.call_id, "type": "function",
                              "function": {"name": it.name, "arguments": it.arguments}})
            elif it.type == "message":
                for c in it.content:
                    if c.type == "output_text":
                        texts.append(c.text)
                    elif c.type == "refusal":
                        refusal = c.refusal
        if texts:
            message["content"] = "".join(texts)
        if calls:
            message["tool_calls"] = calls
        if refusal:
            message["refusal"] = refusal
        if resp.status == "incomplete":
            reason = getattr(resp.incomplete_details, "reason", None)
            finish = "length" if reason == "max_output_tokens" else f"incomplete:{reason}"
        else:
            finish = "tool_calls" if calls else "stop"
        u = resp.usage
        details = getattr(u, "input_tokens_details", None)
        usage = {"prompt_tokens": u.input_tokens, "completion_tokens": u.output_tokens,
                 "cached_tokens": (getattr(details, "cached_tokens", 0) or 0) if details else 0}
        return {"message": message, "usage": usage, "finish_reason": finish,
                "model": resp.model, "request_id": getattr(resp, "_request_id", None)}


class LLM:
    """
    Ledgered, budgeted LLM.

    Arguments:
        config [AgentConfig]
        ledger [Ledger]
        budget [Budget]
        backend [callable or None] - request dict -> response dict; None creates an
            OpenAIBackend lazily on the first live call (so replay needs no API key)
    """

    def __init__(self, config, ledger, budget, backend=None):
        self.config = config
        self.ledger = ledger
        self.budget = budget
        self._backend = backend

    @property
    def backend(self):
        if self._backend is None:
            self.config.check_live_ready()
            self._backend = OpenAIBackend()
        return self._backend

    def complete(self, messages, model=None, tools=None, response_format=None, tool_choice=None):
        request = {
            "model": model or self.config.model,
            "messages": messages,
            "max_completion_tokens": self.config.max_completion_tokens,
        }
        if tools:
            request["tools"] = tools
        if response_format:
            request["response_format"] = response_format
        if tool_choice:
            request["tool_choice"] = tool_choice
        if self.config.reasoning_effort:
            request["reasoning_effort"] = self.config.reasoning_effort

        def call():
            self.config.check_live_ready()
            # worst case: ~1 token per 3 chars of request, plus the full output cap
            est_prompt = len(json.dumps(request)) // 3
            self.budget.check(self.config.cost_usd(est_prompt, 0, self.config.max_completion_tokens))
            out = self.backend(request)
            u = out["usage"]
            cost = self.config.cost_usd(u["prompt_tokens"], u.get("cached_tokens", 0), u["completion_tokens"])
            self.budget.add(cost)
            out["cost_usd"] = round(cost, 6)
            return out

        response, _ = self.ledger.get_or_call("llm", request, call)
        return response


def parse_json_content(response):
    """Parse a structured-output response; raises ValueError on refusal or bad JSON."""
    msg = response["message"]
    if msg.get("refusal"):
        raise ValueError(f"model refused: {msg['refusal']}")
    if response.get("finish_reason") == "length":
        raise ValueError("response truncated (max_completion_tokens)")
    return json.loads(msg["content"])


__all__ = ["LLM", "OpenAIBackend", "Ledger", "Budget", "parse_json_content"]
