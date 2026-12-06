"""Tests for spatial_gnn.priors.sources.go on a tiny synthetic ontology.
Run with pytest, or `python tests/test_go_source.py`."""
import gzip
import os
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from spatial_gnn.priors.schema import ANY_CELL  # noqa: E402
from spatial_gnn.priors.sources.go import (  # noqa: E402
    GOAnnotator, build_go_prior_table, load_family_overrides, load_gaf, load_go_ontology,
    read_term_table, resolve_overlap,
)

# Hierarchy (is_a):
#   cytokine production (P0) <- IL6 production (P1), IL1 production (P2)
#   response to cytokine (R0) <- response to IL6 (R1), response to IL1 (R2)
#   GO:0000099 is an alt_id of P1; GO:0000098 is obsolete, replaced_by P2
OBO = """format-version: 1.2
data-version: releases/test

[Term]
id: GO:0000010
name: cytokine production

[Term]
id: GO:0000011
name: interleukin-6 production
alt_id: GO:0000099
is_a: GO:0000010 ! cytokine production

[Term]
id: GO:0000012
name: interleukin-1 production
is_a: GO:0000010 ! cytokine production

[Term]
id: GO:0000098
name: obsolete IL1 thing
is_obsolete: true
replaced_by: GO:0000012

[Term]
id: GO:0000097
name: obsolete without replacement
is_obsolete: true

[Term]
id: GO:0000020
name: response to cytokine

[Term]
id: GO:0000021
name: response to interleukin-6
is_a: GO:0000020 ! response to cytokine

[Term]
id: GO:0000022
name: response to interleukin-1
is_a: GO:0000020 ! response to cytokine

[Typedef]
id: part_of
name: part of
"""

# columns: db, id, symbol, qualifier, go_id, ref, evidence, with, aspect, name, syn, type, taxon, date, by
GAF_ROWS = [
    ("Il6", "involved_in", "GO:0000011", "IDA"),
    ("Tnf", "involved_in", "GO:0000010", "IEA"),
    ("Il1b", "involved_in", "GO:0000012", "IMP"),
    ("Casp1", "involved_in", "GO:0000012", "IMP"),
    ("Nlrp3", "NOT|involved_in", "GO:0000012", "IDA"),   # NOT -> excluded
    ("Socs3", "involved_in", "GO:0000021", "IDA"),
    ("Stat3", "involved_in", "GO:0000021", "IDA"),
    ("Il6", "involved_in", "GO:0000021", "IDA"),          # in both IL6 production and response
    ("Myd88", "involved_in", "GO:0000022", "IMP"),
    ("Irak4", "involved_in", "GO:0000022", "IMP"),
    ("Jak1", "involved_in", "GO:0000020", "ISS"),
]

TERM_TABLE = """,Production,Response
interleukin-6,GO:0000099,GO:0000021
interleukin-1,"GO:0000012, GO:0000098",GO:0000022
cytokine,GO:0000010,GO:0000020
orphan,GO:0000097,GO:0000021
"""


def _write_inputs(d):
    obo = os.path.join(d, "go-basic.obo")
    with open(obo, "w") as f:
        f.write(OBO)
    gaf = os.path.join(d, "mgi.gaf.gz")
    with gzip.open(gaf, "wt") as f:
        f.write("!gaf-version: 2.2\n!date-generated: 2026-01-01\n!generated-by: PANTHER\n!date-generated: 2025-06-30\n")
        for sym, qual, go, ev in GAF_ROWS:
            f.write("\t".join(["MGI", "MGI:1", sym, qual, go, "PMID:1", ev, "", "P", sym, "", "protein",
                               "taxon:10090", "20260101", "MGI"]) + "\n")
    tt = os.path.join(d, "terms.csv")
    with open(tt, "w") as f:
        f.write(TERM_TABLE)
    return obo, gaf, tt


def _load():
    d = tempfile.mkdtemp()
    obo, gaf, tt = _write_inputs(d)
    terms, ver = load_go_ontology(obo)
    ann, date = load_gaf(gaf)
    return terms, ver, ann, date, read_term_table(tt)


def test_parsers():
    terms, ver, ann, date, tt = _load()
    assert ver == "releases/test" and date == "2026-01-01"
    assert terms["GO:0000099"]["primary"] == "GO:0000011"      # alt_id alias
    assert terms["GO:0000098"]["obsolete"]
    assert len(ann) == len(GAF_ROWS)
    assert tt.loc[1, "production_go"] == ["GO:0000012", "GO:0000098"]


def test_propagation_and_not_filter():
    terms, _, ann, _, _ = _load()
    a = GOAnnotator(terms, ann)
    assert a.genes(["GO:0000010"]) == {"Tnf", "Il6", "Il1b", "Casp1"}   # is_a descendants, no NOT Nlrp3
    assert a.genes(["GO:0000012"]) == {"Il1b", "Casp1"}
    assert GOAnnotator(terms, ann, evidence_codes={"IDA"}).genes(["GO:0000010"]) == {"Il6"}


def test_resolve_ids():
    terms, _, ann, _, _ = _load()
    a = GOAnnotator(terms, ann)
    resolved, changes, unresolved = a.resolve(["GO:0000099", "GO:0000098", "GO:0000097", "GO:1234567"])
    assert resolved == ["GO:0000011", "GO:0000012"]
    assert changes == ["GO:0000099>GO:0000011", "GO:0000098>GO:0000012"]
    assert unresolved == ["GO:0000097(obsolete)", "GO:1234567(unknown)"]


def test_resolve_overlap_policies():
    p, r = {"a", "b"}, {"b", "c"}
    assert resolve_overlap(p, r, "drop_both") == ({"a"}, {"c"}, {"b"})
    assert resolve_overlap(p, r, "keep_in_production") == ({"a", "b"}, {"c"}, {"b"})
    assert resolve_overlap(p, r, "keep_in_response") == ({"a"}, {"b", "c"}, {"b"})


def test_build_table():
    terms, ver, ann, date, tt = _load()
    table, report = build_go_prior_table(tt, terms, ann, go_version=ver, gaf_date=date)
    assert table.validate().ok, str(table.validate())

    rep = report.set_index("signal_name")
    assert not rep.loc["orphan", "kept"] and rep.loc["orphan", "drop_reason"] == "too_few_genes"
    assert rep.loc["interleukin-6", "shared_genes"] == "Il6"
    # Il6 is in both IL6 production and response -> removed from both; production becomes empty
    assert not rep.loc["interleukin-6", "kept"]

    inter = table.interactions.set_index("signal_name")
    assert set(inter.index) == {"interleukin-1", "cytokine"}
    assert (inter["sender_celltype"] == ANY_CELL).all() and (inter["evidence_type"] == "go_annotation").all()
    assert table.signature_genes(inter.loc["interleukin-1", "sender_signature_id"]) == {"Casp1": 1.0, "Il1b": 1.0}
    assert set(table.signatures["role"]) == {"production", "response"}
    assert "GO:0000098" not in inter.loc["interleukin-1", "sources"]      # resolved to current ID
    assert "releases/test" in inter.loc["interleukin-1", "sources"]
    assert inter.loc["interleukin-1", "broader_signals"] == "cytokine"


def test_umbrella_and_family_split():
    terms, ver, ann, date, tt = _load()
    tt = tt.copy()
    tt.loc[0, "production_go"] = ["GO:0000011", "GO:0000012"]  # give IL6 a non-empty production set
    table, report = build_go_prior_table(tt, terms, ann, family_overrides=None)
    fam = table.interactions.set_index("signal_name")["signal_family"]
    assert fam["cytokine"] == "umbrella_cytokine"                 # broader than 2 signals
    assert report.set_index("signal_name").loc["cytokine", "is_umbrella"]

    train, held_out, excluded = table.family_split([fam["interleukin-1"]])
    assert set(held_out.interactions["signal_name"]) == {"interleukin-1"} | (
        {"interleukin-6"} if fam["interleukin-6"] == fam["interleukin-1"] else set())
    assert "cytokine" in excluded and "cytokine" not in set(train.interactions["signal_name"])

    train, held_out, excluded = table.family_split(["umbrella_cytokine"])
    assert len(train) == 0 and set(excluded) == {"interleukin-1", "interleukin-6"}


def test_default_family_overrides_load():
    overrides = load_family_overrides()
    assert overrides["interferon-alpha"] == overrides["interferon-beta"] == "interferon_alpha_beta"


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
            print(f"FAIL {name}: {exc!r}")
            traceback.print_exc()
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
