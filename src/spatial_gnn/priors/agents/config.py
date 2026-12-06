"""Configuration for the agentic prior curation pipeline."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, fields


@dataclass
class AgentConfig:
    """
    Arguments:
        model [str] - LLM used by the curator agent
        verifier_model [str or None] - LLM used by the verifiers (None = same as model)
        price_input_per_mtok, price_cached_input_per_mtok, price_output_per_mtok [float] -
            USD per 1M tokens; required for live runs because the budget cap is enforced
            from token usage (the API does not report cost)
        max_budget_usd [float] - hard cap on LLM spend for one run (live calls only;
            replayed calls are free)
        reasoning_effort [str or None] - passed through to the API if set
        seed [int or None] - passed through to the API if set (best-effort determinism;
            exact reproducibility comes from the call ledger, not the seed)
        max_tool_rounds [int] - max curator turns before it must submit
        max_completion_tokens [int] - per-call output cap (also used for budget pre-checks)
        max_pubmed_results [int] - cap on PMIDs per search
        min_quote_chars [int] - evidence quotes shorter than this are rejected
        confidence_by_n_pmids [dict] - base confidence by number of verified PMIDs
            ("1", "2", "3+")
        db_support_bonus [float] - added when a database/GO row corroborates the claim
        max_confidence [float] - cap on literature-derived confidence
        gold_min_precision [float] - release gate when a gold set is supplied
    """
    model: str = ""
    verifier_model: str | None = None
    price_input_per_mtok: float | None = None
    price_cached_input_per_mtok: float | None = None
    price_output_per_mtok: float | None = None
    max_budget_usd: float = 100.0
    reasoning_effort: str | None = None
    seed: int | None = 0
    max_tool_rounds: int = 12
    max_completion_tokens: int = 16000
    max_pubmed_results: int = 20
    min_quote_chars: int = 20
    confidence_by_n_pmids: dict = field(default_factory=lambda: {"1": 0.4, "2": 0.6, "3+": 0.7})
    db_support_bonus: float = 0.2
    max_confidence: float = 0.9
    gold_min_precision: float = 0.85

    @property
    def verifier(self):
        return self.verifier_model or self.model

    def check_live_ready(self):
        """Raise if a live (non-replay) run is not fully configured."""
        missing = [n for n in ("model", "price_input_per_mtok", "price_output_per_mtok") if not getattr(self, n)]
        if missing:
            raise ValueError(f"agent config is missing {missing}; set them before a live run "
                             f"(prices are needed to enforce the budget cap)")

    def cost_usd(self, prompt_tokens, cached_tokens, completion_tokens):
        cached_price = self.price_cached_input_per_mtok
        if cached_price is None:
            cached_price = self.price_input_per_mtok
        return ((prompt_tokens - cached_tokens) * self.price_input_per_mtok
                + cached_tokens * cached_price
                + completion_tokens * self.price_output_per_mtok) / 1e6

    def confidence_for(self, n_pmids, db_support):
        if n_pmids <= 0:
            return 0.0
        key = "3+" if n_pmids >= 3 else str(n_pmids)
        conf = self.confidence_by_n_pmids[key] + (self.db_support_bonus if db_support else 0.0)
        return round(min(conf, self.max_confidence), 3)

    @classmethod
    def load(cls, path):
        with open(path) as f:
            raw = json.load(f)
        known = {f.name for f in fields(cls)}
        unknown = set(raw) - known - {"_comment"}
        if unknown:
            raise ValueError(f"unknown agent config keys: {sorted(unknown)}")
        return cls(**{k: v for k, v in raw.items() if k in known})

    def to_dict(self):
        return asdict(self)
