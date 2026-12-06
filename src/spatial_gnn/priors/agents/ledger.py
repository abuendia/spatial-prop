"""
Call ledger: content-addressed record of every LLM and external-tool call.

Each request is canonicalized to JSON and hashed; the response is stored under that
hash. In "live" mode a cached response is reused and a miss calls out; in "replay"
mode a miss is an error, so a rebuild from a ledger is byte-for-byte reproducible and
needs neither an API key nor network access.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading

MODES = ("live", "replay")


class LedgerMiss(KeyError):
    pass


class BudgetExceeded(RuntimeError):
    pass


def request_key(kind, request):
    blob = json.dumps({"kind": kind, "request": request}, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class Ledger:
    """
    Append-only JSONL ledger.

    Arguments:
        path [str] - ledger file (created if missing)
        mode [str] - "live" or "replay"
    """

    def __init__(self, path, mode="live"):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        self.path = path
        self.mode = mode
        self._entries = {}
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0
        if os.path.exists(path):
            with open(path) as f:
                for line in f:
                    if line.strip():
                        e = json.loads(line)
                        self._entries[e["key"]] = e
        else:
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)

    def __len__(self):
        return len(self._entries)

    def get_or_call(self, kind, request, call):
        """
        Return the stored response for (kind, request), or ``call()`` it and store the result.
        ``call`` must return a JSON-serializable dict; it may include "_meta" (e.g. usage/cost).
        """
        key = request_key(kind, request)
        with self._lock:
            if key in self._entries:
                self.hits += 1
                return self._entries[key]["response"], True
        if self.mode == "replay":
            raise LedgerMiss(f"no ledger entry for {kind} request {key[:12]} (replay mode)")
        response = call()
        entry = {"key": key, "kind": kind, "request": request, "response": response}
        with self._lock:
            self.misses += 1
            self._entries[key] = entry
            with open(self.path, "a") as f:
                f.write(json.dumps(entry, sort_keys=True, ensure_ascii=False) + "\n")
        return response, False


class Budget:
    """Tracks live LLM spend and refuses calls that could exceed the cap."""

    def __init__(self, cap_usd):
        self.cap_usd = cap_usd
        self.spent_usd = 0.0
        self.calls = 0

    def check(self, worst_case_usd):
        if self.spent_usd + worst_case_usd > self.cap_usd:
            raise BudgetExceeded(f"budget cap ${self.cap_usd:.2f} would be exceeded "
                                 f"(spent ${self.spent_usd:.4f}, next call up to ${worst_case_usd:.4f})")

    def add(self, cost_usd):
        self.spent_usd += cost_usd
        self.calls += 1
