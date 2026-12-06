"""Curator agent: searches PubMed and proposes causal prior entries for one signal."""
from __future__ import annotations

import json
import os

PROMPT_DIR = os.path.join(os.path.dirname(__file__), "prompts")


def load_prompt(name):
    with open(os.path.join(PROMPT_DIR, f"{name}.md")) as f:
        return f.read()


def _fn(name, description, properties, required=None):
    return {"type": "function", "function": {
        "name": name, "description": description, "strict": True,
        "parameters": {"type": "object", "properties": properties,
                       "required": required if required is not None else list(properties),
                       "additionalProperties": False}}}


_GENE_SEND = {"type": "object", "additionalProperties": False, "required": ["gene", "role"], "properties": {
    "gene": {"type": "string"}, "role": {"type": "string", "enum": ["ligand", "biosynthesis"]}}}
_GENE_RECV = {"type": "object", "additionalProperties": False, "required": ["gene", "role", "direction"], "properties": {
    "gene": {"type": "string"}, "role": {"type": "string", "enum": ["receptor", "response"]},
    "direction": {"type": "string", "enum": ["+", "-", ""]}}}
_CELL = {"type": "object", "additionalProperties": False, "required": ["id", "name"], "properties": {
    "id": {"type": "string", "description": "Cell Ontology ID from lookup_cell_type, e.g. CL:0000084"},
    "name": {"type": "string"}}}
_EVIDENCE = {"type": "object", "additionalProperties": False, "required": ["pmid", "quote"], "properties": {
    "pmid": {"type": "string"},
    "quote": {"type": "string", "description": "verbatim text from this PMID's title or abstract"}}}
ENTRY_SCHEMA = {"type": "object", "additionalProperties": False, "properties": {
    "sender_celltype": _CELL, "receiver_celltype": _CELL,
    "context_uberon": {"type": "string"},
    "mode": {"type": "string", "enum": ["secreted", "contact", "ecm", "unknown"]},
    "effect_sign": {"type": "string", "enum": ["+", "-", "unknown"]},
    "sender_genes": {"type": "array", "items": _GENE_SEND},
    "receiver_genes": {"type": "array", "items": _GENE_RECV},
    "evidence": {"type": "array", "items": _EVIDENCE},
    "rationale": {"type": "string"}}}
ENTRY_SCHEMA["required"] = list(ENTRY_SCHEMA["properties"])

CURATOR_TOOLS = [
    _fn("search_pubmed", "Search PubMed; returns PMIDs with titles.",
        {"query": {"type": "string"}, "max_results": {"type": "integer"}}),
    _fn("fetch_abstracts", "Fetch titles and abstracts for up to 10 PMIDs.",
        {"pmids": {"type": "array", "items": {"type": "string"}}}),
    _fn("read_fulltext", "Read the open-access full text of one PMID (Results, figure legends, Discussion). "
        "Returns passages mentioning any focus term, or available=false if the paper is not open access.",
        {"pmid": {"type": "string"}, "focus_terms": {"type": "array", "items": {"type": "string"}}}),
    _fn("lookup_cell_type", "Search the Cell Ontology by cell type name or synonym.",
        {"name": {"type": "string"}}),
    _fn("check_genes", "Resolve gene symbols to official mouse (MGI) symbols.",
        {"symbols": {"type": "array", "items": {"type": "string"}}}),
    _fn("submit_interactions", "Submit the final list of entries (may be empty). Call exactly once.",
        {"entries": {"type": "array", "items": ENTRY_SCHEMA}}),
]


class CuratorTools:
    def __init__(self, pubmed, ontology, genes, max_results=20):
        self.pubmed, self.ontology, self.genes = pubmed, ontology, genes
        self.max_results = max_results

    def search_pubmed(self, query, max_results):
        pmids = self.pubmed.search(query, min(max(int(max_results), 1), self.max_results))
        recs = self.pubmed.fetch(pmids)
        return [{"pmid": p, "title": recs.get(p, {}).get("title", ""), "year": recs.get(p, {}).get("year", "")}
                for p in pmids]

    def fetch_abstracts(self, pmids):
        recs = self.pubmed.fetch(list(pmids)[:10])
        missing = [p for p in pmids[:10] if p not in recs]
        return {"abstracts": recs, "not_found": missing}

    def read_fulltext(self, pmid, focus_terms, max_chars=15000):
        ft = self.pubmed.fulltext(pmid)
        if not ft["available"]:
            return {"pmid": pmid, "available": False, "note": "not in the PMC open-access subset; use the abstract"}
        terms = [t.lower() for t in focus_terms if t and len(t) >= 3]
        body = [p for p in ft["passages"] if p["section"] in ("RESULTS", "FIG", "TABLE", "DISCUSS", "CONCL")]
        hits = [p for p in body if any(t in p["text"].lower() for t in terms)] if terms else body
        out, used = [], 0
        for p in (hits or body):
            if used + len(p["text"]) > max_chars:
                break
            out.append(p)
            used += len(p["text"])
        return {"pmid": pmid, "available": True, "pmcid": ft["pmcid"], "n_passages_total": len(body),
                "n_passages_returned": len(out), "passages": out}

    def lookup_cell_type(self, name):
        return self.ontology.search(name)

    def check_genes(self, symbols):
        out = {}
        for s in symbols:
            sym, how = self.genes.resolve(s)
            out[s] = {"symbol": sym, "match": how}
        return out

    def run(self, name, args):
        if name == "search_pubmed":
            return self.search_pubmed(args["query"], args.get("max_results", self.max_results))
        if name == "fetch_abstracts":
            return self.fetch_abstracts(args["pmids"])
        if name == "read_fulltext":
            return self.read_fulltext(args["pmid"], args.get("focus_terms", []))
        if name == "lookup_cell_type":
            return self.lookup_cell_type(args["name"])
        if name == "check_genes":
            return self.check_genes(args["symbols"])
        raise ValueError(f"unknown tool {name}")


def run_curator(llm, tools, signal_name, context="", max_rounds=12):
    """
    Run the curator agent for one signal.

    Returns:
        dict with "entries" (list of proposed entries), "status" ("submitted", "max_rounds",
        "error"), "rounds" and "transcript" (messages, for auditing)
    """
    task = f"Signal: {signal_name}\nSpecies: mouse"
    if context:
        task += f"\nTissue context of interest: {context}"
    messages = [{"role": "system", "content": load_prompt("curator")}, {"role": "user", "content": task}]

    submit_only = [t for t in CURATOR_TOOLS if t["function"]["name"] == "submit_interactions"]
    for rnd in range(1, max_rounds + 1):
        final = rnd == max_rounds
        if final:
            messages.append({"role": "user", "content": "This is your final turn: call submit_interactions now "
                                                         "with the entries you can support (or an empty list)."})
        elif rnd == max_rounds - 3:
            messages.append({"role": "user", "content": "3 turns left. Finish verifying and prepare to submit."})
        resp = llm.complete(messages, tools=submit_only if final else CURATOR_TOOLS,
                            tool_choice="required" if final else None)
        msg = resp["message"]
        messages.append(msg)
        calls = msg.get("tool_calls") or []
        if not calls:
            if resp.get("finish_reason") == "length" or msg.get("refusal"):
                return {"entries": [], "status": "error", "rounds": rnd, "transcript": messages}
            messages.append({"role": "user", "content": "Call submit_interactions with your entries (or an empty list)."})
            continue
        for call in calls:
            name = call["function"]["name"]
            try:
                args = json.loads(call["function"]["arguments"])
            except json.JSONDecodeError as e:
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps({"error": f"invalid JSON: {e}"})})
                continue
            if name == "submit_interactions":
                return {"entries": args.get("entries", []), "status": "submitted", "rounds": rnd, "transcript": messages}
            try:
                result = tools.run(name, args)
            except Exception as e:  # tool failures go back to the model
                result = {"error": f"{type(e).__name__}: {e}"}
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result, ensure_ascii=False)})
    return {"entries": [], "status": "max_rounds", "rounds": max_rounds, "transcript": messages}
