"""
LLM access through the call ledger and budget.

``LLM.complete`` takes plain-dict messages/tools (OpenAI Chat Completions format) and
returns a plain dict ``{"message": {...}, "usage": {...}, "finish_reason": str}`` so
that every response can be stored in, and replayed from, the ledger.
"""
from __future__ import annotations

import json

from spatial_gnn.priors.agents.ledger import Budget, Ledger


class OpenAIBackend:
    """Calls the OpenAI Chat Completions API. Reads OPENAI_API_KEY from the environment."""

    def __init__(self, client=None):
        if client is None:
            from openai import OpenAI
            client = OpenAI()
        self.client = client

    def __call__(self, request):
        resp = self.client.chat.completions.create(**request)
        choice = resp.choices[0]
        msg = choice.message
        message = {"role": "assistant", "content": msg.content}
        if msg.tool_calls:
            message["tool_calls"] = [
                {"id": tc.id, "type": "function",
                 "function": {"name": tc.function.name, "arguments": tc.function.arguments}}
                for tc in msg.tool_calls
            ]
        if getattr(msg, "refusal", None):
            message["refusal"] = msg.refusal
        u = resp.usage
        details = getattr(u, "prompt_tokens_details", None)
        usage = {
            "prompt_tokens": u.prompt_tokens,
            "completion_tokens": u.completion_tokens,
            "cached_tokens": (getattr(details, "cached_tokens", 0) or 0) if details else 0,
        }
        return {"message": message, "usage": usage, "finish_reason": choice.finish_reason,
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

    def complete(self, messages, model=None, tools=None, response_format=None):
        request = {
            "model": model or self.config.model,
            "messages": messages,
            "max_completion_tokens": self.config.max_completion_tokens,
        }
        if tools:
            request["tools"] = tools
        if response_format:
            request["response_format"] = response_format
        if self.config.reasoning_effort:
            request["reasoning_effort"] = self.config.reasoning_effort
        if self.config.seed is not None:
            request["seed"] = self.config.seed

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
