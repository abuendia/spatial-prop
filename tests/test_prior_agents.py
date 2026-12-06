"""Offline tests for the agentic curation pipeline (scripted LLM, fake PubMed; no network)."""
import json
import os
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from spatial_gnn.priors.agents.config import AgentConfig  # noqa: E402
from spatial_gnn.priors.agents.knowledge import CellOntology, GeneSymbols, PubMed, normalize_text  # noqa: E402
from spatial_gnn.priors.agents.ledger import Budget, BudgetExceeded, Ledger, LedgerMiss  # noqa: E402
from spatial_gnn.priors.agents.llm import LLM  # noqa: E402
from spatial_gnn.priors.agents.pipeline import curate_signals, evaluate_against_gold  # noqa: E402
from spatial_gnn.priors.agents.review import decide, deterministic_checks  # noqa: E402

CL_OBO = """format-version: 1.2
data-version: cl/releases/test

[Term]
id: CL:0000000
name: cell

[Term]
id: CL:0000084
name: T cell
synonym: "T lymphocyte" EXACT []
is_a: CL:0000000

[Term]
id: CL:0000235
name: macrophage
is_a: CL:0000000

[Term]
id: CL:0000129
name: microglial cell
synonym: "microglia" EXACT []
is_a: CL:0000235

[Term]
id: CL:0000999
name: old cell
is_obsolete: true
"""

MRK = ("MGI Accession ID\tChr\tcM Position\tgenome coordinate start\tgenome coordinate end\tstrand\tMarker Symbol\t"
       "Status\tMarker Name\tMarker Type\tFeature Type\tMarker Synonyms (pipe-separated)\n")
for sym, syn in [("Ifng", "IFN-gamma|Ifg"), ("Ifngr1", ""), ("Cxcl10", "IP-10"), ("Stat1", ""), ("Tnf", "TNF-alpha")]:
    MRK += f"MGI:1\t1\t\t\t\t\t{sym}\tO\tname\tGene\tprotein coding gene\t{syn}\n"

ABSTRACT_1 = ("Infiltrating T cells secrete interferon-gamma in the aged brain. "
              "Microglia exposed to IFN-gamma upregulate Cxcl10 and Stat1 expression.")
ABSTRACT_2 = "Neutralization of interferon-gamma reduced microglial activation in aged mice."
EFETCH = f"""<?xml version="1.0"?><PubmedArticleSet>
<PubmedArticle><MedlineCitation><PMID>111</PMID><Article><Journal><Title>J1</Title></Journal>
<ArticleTitle>T cells in the aging brain</ArticleTitle><Abstract><AbstractText>{ABSTRACT_1}</AbstractText></Abstract>
</Article></MedlineCitation></PubmedArticle>
<PubmedArticle><MedlineCitation><PMID>222</PMID><Article><Journal><Title>J2</Title></Journal>
<ArticleTitle>IFNG blockade</ArticleTitle><Abstract><AbstractText Label="RESULTS">{ABSTRACT_2}</AbstractText></Abstract>
</Article></MedlineCitation></PubmedArticle>
</PubmedArticleSet>"""


FULLTEXT_222 = "Single-cell RNA-seq showed that IFN-gamma neutralization reduced Cxcl10 transcripts in microglia but not in astrocytes."
BIOC_222 = json.dumps([{"source": "PMC", "documents": [{"id": "9222", "passages": [
    {"infons": {"section_type": "TITLE", "license": "This file is available for text mining."}, "text": "IFNG blockade"},
    {"infons": {"section_type": "RESULTS"}, "text": FULLTEXT_222},
    {"infons": {"section_type": "REF"}, "text": "Some reference."}]}]}])


class FakeResponse:
    def __init__(self, text, status_code=200):
        self.text = text
        self.status_code = status_code

    def raise_for_status(self):
        pass


class FakeSession:
    def __init__(self):
        self.calls = 0

    def get(self, url, params, timeout):
        self.calls += 1
        if "BioC_json" in url:
            if "/222/" in url:
                return FakeResponse(BIOC_222)
            return FakeResponse("[Error] : No result can be found.")
        if "esearch" in url:
            return FakeResponse(json.dumps({"esearchresult": {"idlist": ["111", "222"]}}))
        ids = set(params["id"].split(","))
        if ids <= {"111", "222"}:
            return FakeResponse(EFETCH)
        return FakeResponse('<?xml version="1.0"?><PubmedArticleSet></PubmedArticleSet>')


GOOD = {"sender_celltype": {"id": "CL:0000084", "name": "T cell"},
        "receiver_celltype": {"id": "CL:0000129", "name": "microglia"},
        "context_uberon": "UBERON:0000955", "mode": "secreted", "effect_sign": "+",
        "sender_genes": [{"gene": "IFN-gamma", "role": "ligand"}],
        "receiver_genes": [{"gene": "Ifngr1", "role": "receptor", "direction": ""},
                           {"gene": "Cxcl10", "role": "response", "direction": "+"},
                           {"gene": "NotAGene1", "role": "response", "direction": "+"}],
        "evidence": [{"pmid": "111", "quote": "Microglia exposed to IFN-gamma upregulate Cxcl10 and Stat1 expression."},
                     {"pmid": "222", "quote": "Neutralization of interferon-gamma reduced microglial activation"}],
        "rationale": "T cell IFNG acts on microglia"}
FAKE_QUOTE = dict(GOOD, receiver_celltype={"id": "CL:0000235", "name": "macrophage"},
                  evidence=[{"pmid": "111", "quote": "Macrophages are the dominant source of interferon in the brain."}])
BAD_CL = dict(GOOD, sender_celltype={"id": "CL:9999999", "name": "made up"})
SKEPTIC_REJECTS = dict(GOOD, sender_celltype={"id": "CL:0000235", "name": "macrophage"},
                       evidence=[GOOD["evidence"][0]])


def scripted_backend(entries):
    """Curator: search -> fetch -> submit. Verifiers: supported, except the skeptic on macrophage senders."""
    calls = {"n": 0}

    def backend(request):
        calls["n"] += 1
        usage = {"prompt_tokens": 1000, "completion_tokens": 200, "cached_tokens": 0}
        if "response_format" in request:
            system, user = request["messages"][0]["content"], request["messages"][1]["content"]
            verdict = "supported"
            if "skeptical" in system and "Sender cell type: macrophage" in user:
                verdict = "unsupported"
            content = json.dumps({"cell_types_supported": True, "direction_supported": True, "genes_supported": True,
                                  "verdict": verdict, "explanation": "test"})
            return {"message": {"role": "assistant", "content": content}, "usage": usage, "finish_reason": "stop"}
        n_tool_msgs = sum(1 for m in request["messages"] if m["role"] == "tool")
        if n_tool_msgs == 0:
            call = ("search_pubmed", {"query": "IFNG microglia", "max_results": 5})
        elif n_tool_msgs == 1:
            call = ("fetch_abstracts", {"pmids": ["111", "222"]})
        else:
            call = ("submit_interactions", {"entries": entries})
        msg = {"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{n_tool_msgs}", "type": "function",
             "function": {"name": call[0], "arguments": json.dumps(call[1])}}]}
        return {"message": msg, "usage": usage, "finish_reason": "tool_calls"}

    backend.calls = calls
    return backend


def _env(d, mode="live", backend=None, session=None, cap=100.0):
    with open(os.path.join(d, "cl.obo"), "w") as f:
        f.write(CL_OBO)
    with open(os.path.join(d, "mrk.rpt"), "w") as f:
        f.write(MRK)
    cfg = AgentConfig(model="test-model", price_input_per_mtok=1.0, price_output_per_mtok=4.0,
                      max_budget_usd=cap, max_completion_tokens=1000)
    ledger = Ledger(os.path.join(d, "ledger.jsonl"), mode=mode)
    llm = LLM(cfg, ledger, Budget(cap), backend=backend)
    pubmed = PubMed(ledger, session=session or FakeSession(), min_interval=0)
    return cfg, ledger, llm, pubmed, CellOntology(os.path.join(d, "cl.obo")), GeneSymbols(os.path.join(d, "mrk.rpt"))


SIGNALS = pd.DataFrame([{"signal_name": "interferon-gamma", "signal_family": "type_ii_interferon", "context": "brain"}])


def test_knowledge_sources():
    with tempfile.TemporaryDirectory() as d:
        _, _, _, pubmed, cl, genes = _env(d)
        assert cl.search("microglia")[0]["id"] == "CL:0000129"
        assert cl.is_valid("CL:0000084") and not cl.is_valid("CL:0000999")
        assert "CL:0000235" in cl.ancestors("CL:0000129")
        assert genes.resolve("IFNG") == ("Ifng", "case")
        assert genes.resolve("IP-10") == ("Cxcl10", "synonym")
        assert genes.resolve("Foo1")[0] is None
        recs = pubmed.fetch(["111", "222"])
        assert recs["222"]["abstract"].startswith("RESULTS:")
        assert normalize_text("IFN–γ  Up") == "ifn-γ up"


def test_deterministic_checks():
    with tempfile.TemporaryDirectory() as d:
        _, _, _, pubmed, cl, genes = _env(d)
        clean, failures, notes = deterministic_checks(GOOD, pubmed, cl, genes)
        assert failures == [], failures
        assert clean["sender_genes"][0]["gene"] == "Ifng"                      # synonym resolved
        assert "NotAGene1" not in {g["gene"] for g in clean["receiver_genes"]}  # unknown gene dropped
        assert clean["verified_pmids"] == ["111", "222"]
        _, failures, _ = deterministic_checks(FAKE_QUOTE, pubmed, cl, genes)
        assert any("verbatim" in f for f in failures)
        _, failures, _ = deterministic_checks(BAD_CL, pubmed, cl, genes)
        assert any("Cell Ontology" in f for f in failures)
        ft_entry = dict(GOOD, evidence=[{"pmid": "222", "quote": FULLTEXT_222}])
        clean, failures, _ = deterministic_checks(ft_entry, pubmed, cl, genes)
        assert failures == [] and clean["evidence"][0]["source"] == "fulltext:RESULTS"
        assert clean["evidence_text"]["222"]["excerpts"] == [FULLTEXT_222]
        paywalled = dict(GOOD, evidence=[{"pmid": "111", "quote": FULLTEXT_222}])  # 111 is not open access
        _, failures, _ = deterministic_checks(paywalled, pubmed, cl, genes)
        assert any("verbatim" in f for f in failures)


def test_decision_rules():
    cfg = AgentConfig(model="m")
    ok = {"a": {"verdict": "supported"}, "b": {"verdict": "supported"}}
    assert decide([], ok, None, 1, cfg) == ("accepted", 0.4, "all checks passed")
    assert decide([], ok, "support", 2, cfg)[1] == 0.8
    assert decide([], ok, "support", 5, cfg)[1] == 0.9                       # capped
    assert decide([], {"a": {"verdict": "supported"}, "b": {"verdict": "overstated"}}, None, 2, cfg)[0] == "rejected"
    assert decide([], ok, "conflict", 3, cfg)[0] == "rejected"
    assert decide(["x"], ok, None, 3, cfg)[0] == "rejected"


def test_pipeline_end_to_end_and_replay():
    entries = [GOOD, FAKE_QUOTE, BAD_CL, SKEPTIC_REJECTS]
    with tempfile.TemporaryDirectory() as d:
        backend = scripted_backend(entries)
        cfg, ledger, llm, pubmed, cl, genes = _env(d, backend=backend)
        proposals, table, runs = curate_signals(SIGNALS, llm, pubmed, cl, genes, log=lambda *_: None)
        assert runs[0]["status"] == "submitted" and len(proposals) == 4
        decisions = dict(zip(proposals["sender_celltype"] + ">" + proposals["receiver_celltype"], proposals["decision"]))
        assert decisions["CL:0000084>CL:0000129"] == "accepted"
        assert decisions["CL:0000084>CL:0000235"] == "rejected"                # fabricated quote
        assert decisions["CL:0000235>CL:0000129"] == "rejected"                # skeptic verifier said no
        assert table.validate().ok and len(table) == 1
        row = table.interactions.iloc[0]
        assert row.evidence_type == "literature" and row.confidence == 0.6     # two verified PMIDs
        assert "PMID:111" in row.sources and row.context == "UBERON:0000955"
        spent, n_calls = llm.budget.spent_usd, backend.calls["n"]
        assert spent > 0 and n_calls == 3 + 2 * 2                              # 3 curator turns + 2 verifiers x 2 entries

        # replay: same outputs, no backend calls, no network, no spend
        cfg2, ledger2, llm2, pubmed2, cl2, genes2 = _env(d, mode="replay", backend=None, session=FakeSession())
        proposals2, table2, _ = curate_signals(SIGNALS, llm2, pubmed2, cl2, genes2, log=lambda *_: None)
        pd.testing.assert_frame_equal(proposals, proposals2)
        pd.testing.assert_frame_equal(table.to_wide(), table2.to_wide())
        assert llm2.budget.spent_usd == 0 and pubmed2.session.calls == 0


def test_replay_miss_and_budget():
    with tempfile.TemporaryDirectory() as d:
        _, _, llm, _, _, _ = _env(d, mode="replay")
        try:
            llm.complete([{"role": "user", "content": "hi"}])
        except LedgerMiss:
            pass
        else:
            raise AssertionError("replay should fail on a ledger miss")
    with tempfile.TemporaryDirectory() as d:
        _, _, llm, _, _, _ = _env(d, backend=scripted_backend([]), cap=0.001)
        try:
            llm.complete([{"role": "user", "content": "hi"}], response_format={"type": "json_schema"})
        except BudgetExceeded:
            pass
        else:
            raise AssertionError("budget cap should block the call")


def test_gold_evaluation():
    proposals = pd.DataFrame([
        {"signal_name": "s", "sender_celltype": "A", "receiver_celltype": "B", "decision": "accepted"},
        {"signal_name": "s", "sender_celltype": "A", "receiver_celltype": "C", "decision": "accepted"},
        {"signal_name": "s", "sender_celltype": "D", "receiver_celltype": "B", "decision": "rejected"},
    ])
    gold = pd.DataFrame([
        {"signal_name": "s", "sender_celltype": "A", "receiver_celltype": "B", "human_label": "accept"},
        {"signal_name": "s", "sender_celltype": "A", "receiver_celltype": "C", "human_label": "reject"},
        {"signal_name": "s", "sender_celltype": "D", "receiver_celltype": "B", "human_label": "accept"},
    ])
    ev = evaluate_against_gold(proposals, gold)
    assert ev["precision"] == 0.5 and ev["recall"] == 0.5


def test_responses_request_translation():
    from spatial_gnn.priors.agents.curator import CURATOR_TOOLS
    from spatial_gnn.priors.agents.llm import OpenAIBackend
    from spatial_gnn.priors.agents.review import VERDICT_FORMAT
    prior_items = [{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "abc"},
                   {"type": "function_call", "call_id": "c1", "name": "check_genes", "arguments": "{}"}]
    req = {"model": "m", "max_completion_tokens": 100, "reasoning_effort": "high", "tools": CURATOR_TOOLS,
           "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                        {"role": "assistant", "content": None, "_items": prior_items},
                        {"role": "tool", "tool_call_id": "c1", "content": "{}"}]}
    out = OpenAIBackend.to_responses_request(req)
    assert out["input"][:2] == [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    assert out["input"][2:4] == prior_items                                  # reasoning passed back verbatim
    assert out["input"][4] == {"type": "function_call_output", "call_id": "c1", "output": "{}"}
    assert out["tools"][0]["type"] == "function" and out["tools"][0]["name"] == "search_pubmed"
    assert out["reasoning"] == {"effort": "high"} and out["store"] is False
    assert out["max_output_tokens"] == 100 and "seed" not in out
    fmt = OpenAIBackend.to_responses_request(dict(req, tools=None, response_format=VERDICT_FORMAT))["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["name"] == "verdict" and fmt["strict"] is True


def test_fulltext_tool():
    from spatial_gnn.priors.agents.curator import CuratorTools
    with tempfile.TemporaryDirectory() as d:
        _, _, _, pubmed, cl, genes = _env(d)
        tools = CuratorTools(pubmed, cl, genes)
        out = tools.run("read_fulltext", {"pmid": "222", "focus_terms": ["microglia"]})
        assert out["available"] and out["passages"] == [{"section": "RESULTS", "text": FULLTEXT_222}]
        assert tools.run("read_fulltext", {"pmid": "111", "focus_terms": []})["available"] is False


def test_merge_conflicts():
    from spatial_gnn.priors.agents.pipeline import merge_entries
    cfg = AgentConfig(model="m")
    def e(sign, pmids, recv):
        return {"sender_celltype": {"id": "CL:1", "name": "a"}, "receiver_celltype": {"id": "CL:2", "name": "b"},
                "mode": "secreted", "effect_sign": sign, "verified_pmids": pmids, "rationale": "",
                "sender_genes": [{"gene": "L", "role": "ligand"}], "receiver_genes": recv}
    up = e("+", ["1"], [{"gene": "R", "role": "receptor", "direction": ""}, {"gene": "G", "role": "response", "direction": "+"}])
    down = e("-", ["2", "3"], [{"gene": "R", "role": "receptor", "direction": ""}, {"gene": "G", "role": "response", "direction": "-"}])
    merged, pmids, _, conf, notes = merge_entries([("s", up, None), ("s", down, None)], cfg)
    assert merged["effect_sign"] == "-" and pmids == {"2", "3"} and conf == 0.6    # minority dropped, not counted
    assert [g["direction"] for g in merged["receiver_genes"] if g["gene"] == "G"] == ["-"]
    tie = e("-", ["4"], [{"gene": "G", "role": "response", "direction": "-"}])
    merged, pmids, _, conf, notes = merge_entries([("s", up, None), ("s", tie, None)], cfg)
    assert merged["effect_sign"] == "unknown" and conf == 0.4
    assert "G" not in {g["gene"] for g in merged["receiver_genes"]}                  # contradictory directions dropped
    assert any("contradictory" in n for n in notes)


def test_final_turn_forces_submit():
    from spatial_gnn.priors.agents.curator import CuratorTools, run_curator
    seen = []
    def backend(request):
        seen.append((len(request["tools"]), request.get("tool_choice")))
        usage = {"prompt_tokens": 10, "completion_tokens": 10, "cached_tokens": 0}
        name = request["tools"][0]["function"]["name"] if len(request["tools"]) == 1 else "check_genes"
        args = {"entries": []} if name == "submit_interactions" else {"symbols": ["Ifng"]}
        msg = {"role": "assistant", "content": None, "tool_calls": [{"id": f"c{len(seen)}", "type": "function",
               "function": {"name": name, "arguments": json.dumps(args)}}]}
        return {"message": msg, "usage": usage, "finish_reason": "tool_calls"}
    with tempfile.TemporaryDirectory() as d:
        _, _, llm, pubmed, cl, genes = _env(d, backend=backend)
        out = run_curator(llm, CuratorTools(pubmed, cl, genes), "x", max_rounds=4)
    assert out["status"] == "submitted" and out["rounds"] == 4
    assert seen[-1] == (1, "required") and all(c is None for _, c in seen[:-1])


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            import traceback
            traceback.print_exc()
            print(f"FAIL {name}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
