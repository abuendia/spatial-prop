"""
Automatic review of curator proposals: deterministic checks, two independent LLM
verifiers, and fixed acceptance / confidence / conflict rules. No human step.
"""
from __future__ import annotations

import json
import re

from spatial_gnn.priors.agents.curator import load_prompt
from spatial_gnn.priors.agents.knowledge import normalize_text
from spatial_gnn.priors.agents.llm import parse_json_content
from spatial_gnn.priors.schema import ANY_CELL, UBERON_PATTERN

VERIFIERS = ("verifier_strict", "verifier_skeptic")

VERDICT_FORMAT = {"type": "json_schema", "json_schema": {"name": "verdict", "strict": True, "schema": {
    "type": "object", "additionalProperties": False,
    "required": ["cell_types_supported", "direction_supported", "genes_supported", "verdict", "explanation"],
    "properties": {
        "cell_types_supported": {"type": "boolean"},
        "direction_supported": {"type": "boolean"},
        "genes_supported": {"type": "boolean"},
        "verdict": {"type": "string", "enum": ["supported", "overstated", "unsupported"]},
        "explanation": {"type": "string"}}}}}


# ---------------------------------------------------------------------------
# Deterministic checks
# ---------------------------------------------------------------------------

def deterministic_checks(entry, pubmed, ontology, genes, min_quote_chars=20):
    """
    Validate and clean one proposed entry.

    Returns:
        clean [dict] - entry with resolved gene symbols, dropped bad genes/evidence,
                       "verified_pmids" and "evidence_text" (abstract + quoted full-text
                       passages for each verified PMID); each evidence item gets a "source"
        failures [list of str] - hard failures; any failure rejects the entry
        notes [list of str] - soft fixes that were applied
    """
    failures, notes = [], []
    clean = json.loads(json.dumps(entry))  # deep copy

    for side in ("sender_celltype", "receiver_celltype"):
        cid = clean[side]["id"]
        if not ontology.is_valid(cid):
            failures.append(f"{side}: invalid or obsolete Cell Ontology ID {cid!r}")
        elif cid == ANY_CELL:
            failures.append(f"{side}: literature entries must name a specific cell type")
        else:
            clean[side]["name"] = ontology.name(cid)

    ctx = clean.get("context_uberon", "")
    if ctx and not UBERON_PATTERN.match(ctx):
        failures.append(f"context_uberon: not an UBERON ID {ctx!r}")

    for side in ("sender_genes", "receiver_genes"):
        kept, seen = [], set()
        for g in clean[side]:
            sym, how = genes.resolve(g["gene"])
            if sym is None:
                notes.append(f"{side}: dropped unknown gene {g['gene']!r}")
                continue
            if how == "synonym":
                notes.append(f"{side}: {g['gene']} -> {sym}")
            if sym in seen:
                continue
            seen.add(sym)
            kept.append(dict(g, gene=sym))
        clean[side] = kept
    shared = {g["gene"] for g in clean["sender_genes"]} & {g["gene"] for g in clean["receiver_genes"]}
    if shared:
        notes.append(f"dropped genes in both sender and receiver signals: {sorted(shared)}")
        clean["receiver_genes"] = [g for g in clean["receiver_genes"] if g["gene"] not in shared]
    if not clean["sender_genes"]:
        failures.append("no valid sender genes")
    if not any(g["role"] in ("receptor", "response") for g in clean["receiver_genes"]):
        failures.append("no valid receiver genes")

    pmids = sorted({str(e["pmid"]).strip() for e in clean["evidence"]})
    records = pubmed.fetch(pmids) if pmids else {}
    verified, kept_ev, evidence_text = set(), [], {}
    for e in clean["evidence"]:
        pmid = str(e["pmid"]).strip()
        rec = records.get(pmid)
        if rec is None:
            notes.append(f"evidence: PMID {pmid} not found")
            continue
        quote = normalize_text(e["quote"])
        if len(quote) < min_quote_chars:
            notes.append(f"evidence: quote for PMID {pmid} too short")
            continue
        source, excerpt = None, None
        if quote in normalize_text(rec["title"] + " " + rec["abstract"]):
            source = "abstract"
        else:
            ft = pubmed.fulltext(pmid)
            for psg in ft.get("passages", []) if ft.get("available") else []:
                if quote in normalize_text(psg["text"]):
                    source, excerpt = f"fulltext:{psg['section']}", psg["text"]
                    break
        if source is None:
            notes.append(f"evidence: quote for PMID {pmid} not found verbatim in abstract or open-access full text")
            continue
        verified.add(pmid)
        kept_ev.append(dict(e, pmid=pmid, source=source))
        et = evidence_text.setdefault(pmid, dict(rec, excerpts=[]))
        if excerpt and excerpt not in et["excerpts"]:
            et["excerpts"].append(excerpt)
    clean["evidence"] = kept_ev
    clean["verified_pmids"] = sorted(verified)
    clean["evidence_text"] = {p: evidence_text[p] for p in sorted(verified)}
    if not verified:
        failures.append("no evidence with a verified PMID and verbatim quote")
    return clean, failures, notes


# ---------------------------------------------------------------------------
# LLM verifiers
# ---------------------------------------------------------------------------

def claim_text(signal_name, entry):
    recv = ", ".join(f"{g['gene']} ({g['role']}{(' ' + g['direction']) if g.get('direction') else ''})"
                     for g in entry["receiver_genes"])
    return (f"Signal: {signal_name}\n"
            f"Sender cell type: {entry['sender_celltype']['name']} ({entry['sender_celltype']['id']})\n"
            f"Sender genes: {', '.join(g['gene'] for g in entry['sender_genes'])}\n"
            f"Receiver cell type: {entry['receiver_celltype']['name']} ({entry['receiver_celltype']['id']})\n"
            f"Receiver genes: {recv}\n"
            f"Effect on receiver signature: {entry['effect_sign']}\n"
            f"Tissue context: {entry.get('context_uberon') or 'general'}")


def verify(llm, signal_name, entry, verifier):
    blocks = []
    for p, r in entry["evidence_text"].items():
        block = f"PMID {p} ({r['year']}): {r['title']}\nAbstract: {r['abstract']}"
        for ex in r.get("excerpts", []):
            block += f"\nFull-text excerpt: {ex}"
        blocks.append(block)
    messages = [
        {"role": "system", "content": load_prompt(verifier)},
        {"role": "user", "content": f"CLAIM\n{claim_text(signal_name, entry)}\n\nEVIDENCE\n" + "\n\n".join(blocks)},
    ]
    resp = llm.complete(messages, model=llm.config.verifier, response_format=VERDICT_FORMAT)
    try:
        return parse_json_content(resp)
    except (ValueError, json.JSONDecodeError) as e:
        return {"verdict": "unsupported", "explanation": f"verifier error: {e}",
                "cell_types_supported": False, "direction_supported": False, "genes_supported": False}


# ---------------------------------------------------------------------------
# Decision rules
# ---------------------------------------------------------------------------

def _compatible(a, b, ontology):
    return a == b or a == ANY_CELL or b == ANY_CELL or a in ontology.ancestors(b) or b in ontology.ancestors(a)


def database_relation(signal_name, entry, existing, ontology):
    """
    Compare with existing database-derived rows (evidence_type curated_db or perturbation).

    Returns ("support" | "conflict" | None, interaction_id or None)
    """
    if existing is None or len(existing) == 0:
        return None, None
    inter = existing.interactions
    rows = inter[(inter["signal_name"].str.lower() == signal_name.lower())
                 & inter["evidence_type"].isin(["curated_db", "perturbation"])]
    for r in rows.itertuples(index=False):
        if (_compatible(r.sender_celltype, entry["sender_celltype"]["id"], ontology)
                and _compatible(r.receiver_celltype, entry["receiver_celltype"]["id"], ontology)):
            if {r.effect_sign, entry["effect_sign"]} == {"+", "-"}:
                return "conflict", r.interaction_id
            return "support", r.interaction_id
    return None, None


def decide(failures, verdicts, db_relation, n_pmids, config):
    """
    Fixed acceptance rule:
      - any deterministic failure -> reject
      - a conflict with a database row -> reject (database wins)
      - both verifiers must return "supported" -> otherwise reject
      - confidence from the number of verified PMIDs, plus a bonus for database support

    Returns (decision, confidence, reason)
    """
    if failures:
        return "rejected", 0.0, "checks: " + "; ".join(failures)
    if db_relation == "conflict":
        return "rejected", 0.0, "conflicts with a database row"
    bad = [f"{name}={v['verdict']}" for name, v in verdicts.items() if v["verdict"] != "supported"]
    if bad:
        return "rejected", 0.0, "verifiers: " + ", ".join(bad)
    return "accepted", config.confidence_for(n_pmids, db_relation == "support"), "all checks passed"


def slugify(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
