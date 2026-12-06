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
    "verified_pmids", "quotes", "verdict_strict", "verdict_skeptic", "db_relation", "decision",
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


def build_table(accepted, config, existing=None, ontology=None):
    """Merge accepted entries that make the same claim and convert them to PriorTable rows."""
    merged = OrderedDict()
    for name, family, e, relation in accepted:
        key = (name, e["sender_celltype"]["id"], e["receiver_celltype"]["id"], e.get("context_uberon", ""))
        if key not in merged:
            merged[key] = {"name": name, "family": family, "entry": json.loads(json.dumps(e)),
                           "pmids": set(e["verified_pmids"]), "db_support": relation == "support"}
            continue
        m = merged[key]
        m["pmids"] |= set(e["verified_pmids"])
        m["db_support"] |= relation == "support"
        for side in ("sender_genes", "receiver_genes"):
            have = {g["gene"] for g in m["entry"][side]}
            m["entry"][side] += [g for g in e[side] if g["gene"] not in have]

    interactions, signatures = [], []
    for (name, sender, receiver, context), m in merged.items():
        e = m["entry"]
        send_genes = {g["gene"] for g in e["sender_genes"]}
        e["receiver_genes"] = [g for g in e["receiver_genes"] if g["gene"] not in send_genes]
        iid = make_interaction_id(f"lit_{slugify(name)}", sender, receiver, context or None)
        sid, rid = f"{iid}__send", f"{iid}__recv"
        interactions.append({
            "interaction_id": iid, "signal_name": name, "signal_family": m["family"],
            "sender_celltype": sender, "receiver_celltype": receiver,
            "sender_signature_id": sid, "receiver_signature_id": rid,
            "mode": e["mode"], "effect_sign": e["effect_sign"], "evidence_type": "literature",
            "confidence": config.confidence_for(len(m["pmids"]), m["db_support"]),
            "species": "mouse",
            "sources": ";".join(f"PMID:{p}" for p in sorted(m["pmids"])) + f";agent:{config.model};prompts:{prompt_version()}",
            "context": context or None,
            "sender_celltype_name": e["sender_celltype"]["name"],
            "receiver_celltype_name": e["receiver_celltype"]["name"],
            "notes": e.get("rationale", ""),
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
