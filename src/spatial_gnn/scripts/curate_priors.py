"""
Agentic literature curation of causal priors (sender/receiver cell types + signatures).

Live run (needs OPENAI_API_KEY in the environment and model/prices in the config):
    python -m spatial_gnn.scripts.curate_priors --signals pilot_signals.tsv \
        --config agent_config.json --raw_dir /path/to/priors_raw --out_dir runs/pilot --mode pilot

Replay (offline, no API key; reproduces a run exactly from its ledger):
    python -m spatial_gnn.scripts.curate_priors ... --replay

--mode pilot also writes review_sheet.tsv; label it (accept/reject) to make the gold set.
--gold review_sheet.tsv evaluates the run against the gold set and fails the run if
precision < config.gold_min_precision.
"""
import argparse
import json
import os
import sys
import time

import pandas as pd

from spatial_gnn.priors.agents.config import AgentConfig
from spatial_gnn.priors.agents.knowledge import CellOntology, GeneSymbols, PubMed
from spatial_gnn.priors.agents.ledger import Budget, BudgetExceeded, Ledger
from spatial_gnn.priors.agents.llm import LLM
from spatial_gnn.priors.agents.pipeline import (curate_signals, evaluate_against_gold, load_gold,
                                                prompt_version, write_review_sheet)
from spatial_gnn.priors.schema import PriorTable


DEFAULT_KEY_FILE = os.path.expanduser("~/.config/spatialprop/openai_key")


def load_api_key(key_file):
    """Use OPENAI_API_KEY if set, else read it from a private key file (outside the repo)."""
    if os.environ.get("OPENAI_API_KEY"):
        return
    if key_file and os.path.exists(key_file):
        if os.stat(key_file).st_mode & 0o077:
            sys.exit(f"{key_file} is readable by other users; run: chmod 600 {key_file}")
        with open(key_file) as f:
            os.environ["OPENAI_API_KEY"] = f.read().strip()
        return
    sys.exit(f"no API key: set OPENAI_API_KEY or create {key_file} (chmod 600)")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--signals", required=True, help="TSV with signal_name [, signal_family, context]")
    p.add_argument("--config", required=True, help="agent config JSON")
    p.add_argument("--raw_dir", required=True, help="dir with cl/cl-basic.obo and mgi/MRK_List2.rpt")
    p.add_argument("--out_dir", required=True)
    p.add_argument("--ledger", default=None, help="ledger file (default: <out_dir>/ledger.jsonl)")
    p.add_argument("--existing", default=None, help="PriorTable dir with database rows (support/conflict rules)")
    p.add_argument("--mode", choices=["pilot", "auto"], default="auto")
    p.add_argument("--gold", default=None, help="labeled review sheet to evaluate against")
    p.add_argument("--replay", action="store_true", help="use only the ledger; no API or network calls")
    p.add_argument("--key_file", default=DEFAULT_KEY_FILE, help="private file with the OpenAI API key")
    p.add_argument("--limit", type=int, default=None, help="only the first N signals")
    args = p.parse_args()

    config = AgentConfig.load(args.config)
    if not args.replay:
        config.check_live_ready()
        load_api_key(args.key_file)

    os.makedirs(args.out_dir, exist_ok=True)
    ledger = Ledger(args.ledger or os.path.join(args.out_dir, "ledger.jsonl"), mode="replay" if args.replay else "live")
    budget = Budget(config.max_budget_usd)
    llm = LLM(config, ledger, budget)
    pubmed = PubMed(ledger, api_key=os.environ.get("NCBI_API_KEY"))
    ontology = CellOntology(os.path.join(args.raw_dir, "cl", "cl-basic.obo"))
    genes = GeneSymbols(os.path.join(args.raw_dir, "mgi", "MRK_List2.rpt"))
    existing = PriorTable.read(args.existing, validate=False) if args.existing else None

    signals = pd.read_csv(args.signals, sep="\t", dtype=str, keep_default_na=False)
    if args.limit:
        signals = signals.head(args.limit)

    t0 = time.time()
    status = "ok"
    try:
        proposals, table, runs = curate_signals(signals, llm, pubmed, ontology, genes, existing=existing)
    except BudgetExceeded as e:
        sys.exit(f"stopped: {e}. Completed calls are in the ledger; rerun to resume.")

    report = table.validate()
    proposals.to_csv(os.path.join(args.out_dir, "proposals.tsv"), sep="\t", index=False)
    pd.DataFrame(runs).to_csv(os.path.join(args.out_dir, "curator_runs.tsv"), sep="\t", index=False)
    if report.ok:
        table.write(os.path.join(args.out_dir, "table"))
    else:
        status = "invalid_table"
    if args.mode == "pilot":
        write_review_sheet(proposals, os.path.join(args.out_dir, "review_sheet.tsv"))

    summary = {
        "status": status,
        "mode": args.mode,
        "replay": args.replay,
        "model": config.model,
        "verifier_model": config.verifier,
        "prompt_version": prompt_version(),
        "cell_ontology": ontology.version,
        "n_signals": int(len(signals)),
        "n_proposals": int(len(proposals)),
        "n_accepted": int((proposals["decision"] == "accepted").sum()) if len(proposals) else 0,
        "n_interactions": int(len(table)),
        "spent_usd_this_run": round(budget.spent_usd, 4),
        "live_llm_calls": budget.calls,
        "ledger_hits": ledger.hits,
        "ledger_entries": len(ledger),
        "validation": str(report),
        "config": config.to_dict(),
        "seconds": round(time.time() - t0, 1),
    }
    if args.gold:
        ev = evaluate_against_gold(proposals, load_gold(args.gold))
        summary["gold_eval"] = ev
        if ev["precision"] is not None and ev["precision"] < config.gold_min_precision:
            summary["status"] = "failed_gold_precision"
    with open(os.path.join(args.out_dir, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k not in ("config", "validation")}, indent=2))
    if summary["status"] != "ok":
        sys.exit(1)


if __name__ == "__main__":
    main()
