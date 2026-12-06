"""
End-to-end curation run: curator -> deterministic checks -> two verifiers -> fixed
decision rules -> PriorTable rows. Fully automatic; the pilot mode only additionally
writes a review sheet whose human labels become the gold set for later runs.
"""
from __future__ import annotations

import hashlib
import json
import os
from collections import OrderedDict

import pandas as pd

from spatial_gnn.priors.agents.curator import PROMPT_DIR, CuratorTools, run_curator
from spatial_gnn.priors.agents.review import (VERIFIERS, database_relation, decide, deterministic_checks,
                                              slugify, verify)
from spatial_gnn.priors.schema import PriorTable, make_interaction_id

PROPOSAL_COLUMNS = [
    "signal_name", "signal_family", "sender_celltype", "sender_celltype_name", "receiver_celltype",
    "receiver_celltype_name", "context", "mode", "effect_sign", "sender_genes", "receiver_genes",
    "verified_pmids", "quotes", "quote_sources", "verdict_strict", "verdict_skeptic", "db_relation", "decision",
    "confidence", "reason", "check_notes", "rationale",
]


def prompt_version():
    h = hashlib.sha256()
    for name in sorted(os.listdir(PROMPT_DIR)):
        with open(os.path.join(PROMPT_DIR, name), "rb") as f:
            h.update(name.encode() + b"\0" + f.read())
    return h.hexdigest()[:12]


def curate_signals(signals, llm, pubmed, ontology, genes, existing=None, log=print):
    """
    Arguments:
        signals [pd.DataFrame] - columns signal_name, and optional signal_family, context
        llm [LLM], pubmed [PubMed], ontology [CellOntology], genes [GeneSymbols]
        existing [PriorTable or None] - database-derived rows used for support/conflict rules

    Returns:
        proposals [pd.DataFrame] - one row per proposed entry with its checks and decision
        table [PriorTable] - accepted entries (merged per signal/sender/receiver/context)
        runs [list of dict] - per-signal curator status
    """
    config = llm.config
    tools = CuratorTools(pubmed, ontology, genes, max_results=config.max_pubmed_results)
    rows, runs, accepted = [], [], []

    for sig in signals.itertuples(index=False):
        name = sig.signal_name
        family = getattr(sig, "signal_family", None) or slugify(name)
        context = getattr(sig, "context", "") or ""
        result = run_curator(llm, tools, name, context=context, max_rounds=config.max_tool_rounds)
        runs.append({"signal_name": name, "status": result["status"], "rounds": result["rounds"],
                     "n_entries": len(result["entries"])})
        log(f"[{name}] curator {result['status']} after {result['rounds']} rounds, "
            f"{len(result['entries'])} entries (spent ${llm.budget.spent_usd:.2f})")

        for entry in result["entries"]:
            clean, failures, notes = deterministic_checks(entry, pubmed, ontology, genes, config.min_quote_chars)
            verdicts = {}
            if not failures:
                for v in VERIFIERS:
                    verdicts[v] = verify(llm, name, clean, v)
            relation, rel_id = (database_relation(name, clean, existing, ontology) if not failures else (None, None))
            decision, confidence, reason = decide(failures, verdicts, relation, len(clean["verified_pmids"]), config)
            rows.append({
                "signal_name": name,
                "signal_family": family,
                "sender_celltype": clean["sender_celltype"]["id"],
                "sender_celltype_name": clean["sender_celltype"]["name"],
                "receiver_celltype": clean["receiver_celltype"]["id"],
                "receiver_celltype_name": clean["receiver_celltype"]["name"],
                "context": clean.get("context_uberon", ""),
                "mode": clean["mode"],
                "effect_sign": clean["effect_sign"],
                "sender_genes": ",".join(f"{g['gene']}:{g['role']}" for g in clean["sender_genes"]),
                "receiver_genes": ",".join(f"{g['gene']}:{g['role']}{g.get('direction') or ''}"
                                           for g in clean["receiver_genes"]),
                "verified_pmids": ";".join(clean["verified_pmids"]),
                "quotes": json.dumps({e["pmid"]: e["quote"] for e in clean["evidence"]}, ensure_ascii=False),
                "quote_sources": ";".join(f"{e['pmid']}:{e['source']}" for e in clean["evidence"]),
                "verdict_strict": verdicts.get("verifier_strict", {}).get("verdict", ""),
                "verdict_skeptic": verdicts.get("verifier_skeptic", {}).get("verdict", ""),
                "db_relation": f"{relation}:{rel_id}" if relation else "",
                "decision": decision,
                "confidence": confidence,
                "reason": reason,
                "check_notes": " | ".join(notes),
                "rationale": clean.get("rationale", ""),
            })
            if decision == "accepted":
                accepted.append((name, family, clean, relation))

    proposals = pd.DataFrame(rows, columns=PROPOSAL_COLUMNS)
    table = build_table(accepted, llm.config, existing, ontology)
    return proposals, table, runs


def merge_entries(group, config):
    """
    Merge accepted entries that make the same claim (same signal, sender, receiver, context).

    Rules (no human step):
      - effect_sign: vote weighted by each entry's number of verified PMIDs ("unknown" entries
        abstain). Entries on the losing side are dropped and do not count toward confidence.
        A tie gives effect_sign "unknown" and the minimum (1-PMID) confidence.
      - genes: union over kept entries; a response gene with contradictory directions is dropped.
      - confidence: from the PMIDs of kept entries (+ database-support bonus).

    Returns (entry, pmids, db_support, confidence, notes)
    """
    notes = []
    votes = {"+": 0, "-": 0}
    for _, e, _ in group:
        if e["effect_sign"] in votes:
            votes[e["effect_sign"]] += len(e["verified_pmids"])
    tie = votes["+"] > 0 and votes["+"] == votes["-"]
    if tie:
        sign = "unknown"
        kept = group
        notes.append(f"conflicting effect signs with equal evidence ({votes}); sign set to unknown")
    elif votes["+"] or votes["-"]:
        sign = "+" if votes["+"] > votes["-"] else "-"
        kept = [g for g in group if g[1]["effect_sign"] in (sign, "unknown")]
        if len(kept) < len(group):
            notes.append(f"dropped {len(group) - len(kept)} entr(y/ies) with the minority effect sign (votes {votes})")
    else:
        sign, kept = "unknown", group

    merged = json.loads(json.dumps(kept[0][1]))
    merged["effect_sign"] = sign
    pmids, db_support = set(), False
    for _, e, relation in kept:
        pmids |= set(e["verified_pmids"])
        db_support |= relation == "support"
    for side in ("sender_genes", "receiver_genes"):
        genes = OrderedDict()
        for _, e, _ in kept:
            for g in e[side]:
                genes.setdefault(g["gene"], []).append(g)
        out = []
        for gene, gs in genes.items():
            dirs = {g.get("direction") or "" for g in gs} - {""}
            if len(dirs) > 1:
                notes.append(f"dropped {gene}: contradictory directions {sorted(dirs)}")
                continue
            out.append(dict(gs[0], direction=next(iter(dirs)) if dirs else gs[0].get("direction", "")))
        merged[side] = out
    send = {g["gene"] for g in merged["sender_genes"]}
    merged["receiver_genes"] = [g for g in merged["receiver_genes"] if g["gene"] not in send]
    confidence = config.confidence_for(1, False) if tie else config.confidence_for(len(pmids), db_support)
    if len(group) > 1:
        notes.insert(0, f"merged {len(group)} entries")
    return merged, pmids, db_support, confidence, notes


def build_table(accepted, config, existing=None, ontology=None):
    """Merge accepted entries that make the same claim and convert them to PriorTable rows."""
    groups = OrderedDict()
    for name, family, e, relation in accepted:
        key = (name, e["sender_celltype"]["id"], e["receiver_celltype"]["id"], e.get("context_uberon", ""))
        groups.setdefault(key, {"family": family, "items": []})["items"].append((name, e, relation))

    interactions, signatures = [], []
    for (name, sender, receiver, context), grp in groups.items():
        e, pmids, _, confidence, merge_notes = merge_entries(grp["items"], config)
        iid = make_interaction_id(f"lit_{slugify(name)}", sender, receiver, context or None)
        sid, rid = f"{iid}__send", f"{iid}__recv"
        rationale = " || ".join(x[1].get("rationale", "") for x in grp["items"] if x[1].get("rationale"))
        interactions.append({
            "interaction_id": iid, "signal_name": name, "signal_family": grp["family"],
            "sender_celltype": sender, "receiver_celltype": receiver,
            "sender_signature_id": sid, "receiver_signature_id": rid,
            "mode": e["mode"], "effect_sign": e["effect_sign"], "evidence_type": "literature",
            "confidence": confidence,
            "species": "mouse",
            "sources": ";".join(f"PMID:{p}" for p in sorted(pmids)) + f";agent:{config.model};prompts:{prompt_version()}",
            "context": context or None,
            "sender_celltype_name": e["sender_celltype"]["name"],
            "receiver_celltype_name": e["receiver_celltype"]["name"],
            "notes": " | ".join(merge_notes + ([rationale] if rationale else [])),
        })
        signatures += [{"signature_id": sid, "gene": g["gene"], "role": g["role"]} for g in e["sender_genes"]]
        signatures += [{"signature_id": rid, "gene": g["gene"], "role": g["role"],
                        "direction": g.get("direction") or None} for g in e["receiver_genes"]]
    return PriorTable(pd.DataFrame(interactions), pd.DataFrame(signatures))


# ---------------------------------------------------------------------------
# Gold set (from the pilot review) and regression evaluation
# ---------------------------------------------------------------------------

GOLD_KEY = ["signal_name", "sender_celltype", "receiver_celltype"]


def write_review_sheet(proposals, path):
    """Pilot only: proposals plus an empty human_label column (accept / reject)."""
    sheet = proposals.copy()
    sheet.insert(0, "human_label", "")
    sheet.insert(1, "human_comment", "")
    sheet.to_csv(path, sep="\t", index=False)


def load_gold(path):
    """Read a filled-in review sheet; returns rows with human_label in {accept, reject}."""
    sheet = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    sheet["human_label"] = sheet["human_label"].str.strip().str.lower()
    gold = sheet[sheet["human_label"].isin(["accept", "reject"])]
    return gold[GOLD_KEY + ["human_label"]].drop_duplicates(GOLD_KEY, keep="last")


def evaluate_against_gold(proposals, gold):
    """
    Precision: of auto-accepted proposals that have a gold label, the fraction labeled accept.
    Recall: of gold accepts for the signals in this run, the fraction auto-accepted.
    """
    signals = set(proposals["signal_name"])
    gold = gold[gold["signal_name"].isin(signals)]
    acc = proposals[proposals["decision"] == "accepted"][GOLD_KEY].drop_duplicates()
    labeled = acc.merge(gold, on=GOLD_KEY, how="inner")
    gold_acc = gold[gold["human_label"] == "accept"][GOLD_KEY]
    found = gold_acc.merge(acc, on=GOLD_KEY, how="inner")
    precision = (labeled["human_label"] == "accept").mean() if len(labeled) else float("nan")
    recall = len(found) / len(gold_acc) if len(gold_acc) else float("nan")
    return {"n_gold": int(len(gold)), "n_accepted_labeled": int(len(labeled)),
            "n_accepted_unlabeled": int(len(acc) - len(labeled)),
            "precision": None if pd.isna(precision) else round(float(precision), 4),
            "recall": None if pd.isna(recall) else round(float(recall), 4)}
