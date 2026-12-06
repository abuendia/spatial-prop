"""Tests for spatial_gnn.priors.schema. Run with pytest, or `python tests/test_prior_schema.py`."""
import os
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from spatial_gnn.priors.schema import ANY_CELL, PriorTable, PriorValidationError, make_interaction_id  # noqa: E402

T_CELL, MICROGLIA, ASTRO = "CL:0000084", "CL:0000129", "CL:0000127"


def _interaction(signal, sender, receiver, send_sig, recv_sig, family, **kw):
    row = dict(
        interaction_id=make_interaction_id(signal, sender, receiver, kw.get("context")),
        signal_name=signal, signal_family=family,
        sender_celltype=sender, receiver_celltype=receiver,
        sender_signature_id=send_sig, receiver_signature_id=recv_sig,
        mode="secreted", effect_sign="+", evidence_type="literature",
        confidence=0.9, species="mouse", sources="PMID:0000000",
    )
    row.update(kw)
    return row


def make_table():
    interactions = [
        _interaction("IFNG", T_CELL, MICROGLIA, "s_ifng", "r_ifng", "interferon"),
        _interaction("IL6", ANY_CELL, ASTRO, "s_il6", "r_il6", "interleukin",
                     evidence_type="go_annotation", confidence=0.5, sources="GO:0032635"),
    ]
    signatures = [
        dict(signature_id="s_ifng", gene="Ifng", role="ligand"),
        dict(signature_id="r_ifng", gene="Ifngr1", role="receptor"),
        dict(signature_id="r_ifng", gene="Cxcl10", role="response", weight=0.8, direction="+"),
        dict(signature_id="r_ifng", gene="Stat1", role="response", weight=0.6, direction="+"),
        dict(signature_id="s_il6", gene="Il6", role="ligand"),
        dict(signature_id="r_il6", gene="Socs3", role="response"),
        dict(signature_id="r_il6", gene="Stat3", role="response"),
    ]
    return PriorTable(pd.DataFrame(interactions), pd.DataFrame(signatures))


def _errors_mention(table, text):
    report = table.validate()
    assert any(text in e for e in report.errors), f"expected error containing {text!r}, got:\n{report}"


def test_valid_table_passes():
    table = make_table()
    report = table.validate()
    assert report.ok, str(report)


def test_missing_required_value():
    t = make_table()
    t.interactions.loc[0, "sources"] = ""
    _errors_mention(t, "interactions.sources")


def test_bad_vocab_and_ids():
    t = make_table()
    t.interactions.loc[0, "mode"] = "telepathy"
    t.interactions.loc[1, "sender_celltype"] = "T cell"
    t.interactions.loc[1, "context"] = "brain"
    t.signatures.loc[0, "role"] = "hormone"
    _errors_mention(t, "interactions.mode")
    _errors_mention(t, "not Cell Ontology IDs")
    _errors_mention(t, "not UBERON IDs")
    _errors_mention(t, "signatures.role")


def test_confidence_range():
    t = make_table()
    t.interactions.loc[0, "confidence"] = 1.5
    _errors_mention(t, "interactions.confidence")


def test_sender_receiver_gene_overlap():
    t = make_table()
    t.signatures = pd.concat([t.signatures, pd.DataFrame([dict(signature_id="r_ifng", gene="Ifng", role="response")])],
                             ignore_index=True)
    _errors_mention(t, "shared between sender and receiver")


def test_role_side_mismatch():
    t = make_table()
    t.signatures.loc[t.signatures.gene == "Ifng", "role"] = "receptor"
    _errors_mention(t, "used as sender contain non-sender roles")


def test_mixed_roles_in_signature():
    t = make_table()
    t.signatures = pd.concat([t.signatures, pd.DataFrame([dict(signature_id="s_ifng", gene="Ifngr2", role="receptor")])],
                             ignore_index=True)
    _errors_mention(t, "mix sender roles")


def test_dangling_signature_and_duplicate_key():
    t = make_table()
    t.interactions.loc[1, "receiver_signature_id"] = "missing"
    _errors_mention(t, "references unknown signatures")

    t = make_table()
    dup = t.interactions.iloc[[0]].copy()
    dup["interaction_id"] = "other_id"
    t.interactions = pd.concat([t.interactions, dup], ignore_index=True)
    _errors_mention(t, "merge them")


def test_negative_weight_and_partial_weight_warning():
    t = make_table()
    t.signatures.loc[t.signatures.gene == "Cxcl10", "weight"] = -1
    _errors_mention(t, "signatures.weight")

    # unweighted receptor + weighted responses is the normal pattern: no warning
    assert not any("partially weighted" in w for w in make_table().validate().warnings)

    t = make_table()
    t.signatures = pd.concat([t.signatures, pd.DataFrame([dict(signature_id="r_ifng", gene="Irf1", role="response")])],
                             ignore_index=True)
    report = t.validate()
    assert report.ok
    assert any("partially weighted" in w and "r_ifng/response" in w for w in report.warnings)


def test_small_signature_warning_receivers_only():
    assert make_table().validate().warnings == []  # single-ligand senders are fine
    t = make_table()
    t.signatures = t.signatures[t.signatures.gene != "Stat3"]
    assert any("receiver signature" in w and "r_il6" in w for w in t.validate().warnings)


def test_signature_genes_defaults_weight():
    t = make_table()
    assert t.signature_genes("r_il6") == {"Socs3": 1.0, "Stat3": 1.0}
    assert t.signature_genes("r_ifng", roles={"response"}) == {"Cxcl10": 0.8, "Stat1": 0.6}


def test_wide_view():
    wide = make_table().to_wide()
    assert list(wide.columns[:5]) == ["signal_name", "sender_celltype", "sender_signal", "receiver_celltype", "receiver_signal"]
    row = wide.iloc[0]
    assert row.sender_signal == "Ifng"
    assert row.receiver_signal == "Ifngr1,Cxcl10:0.8,Stat1:0.6"


def test_family_split():
    t = make_table()
    train = t.subset(exclude_families=["interferon"])
    held_out = t.subset(families=["interferon"])
    assert train.families() == ["interleukin"] and held_out.families() == ["interferon"]
    assert set(train.signatures.signature_id) == {"s_il6", "r_il6"}
    assert train.validate().ok and held_out.validate().ok


def test_roundtrip_io():
    t = make_table()
    with tempfile.TemporaryDirectory() as d:
        t.write(d)
        assert {"interactions.tsv", "signatures.tsv", "prior_table_wide.tsv", "SCHEMA_VERSION"} <= set(os.listdir(d))
        t2 = PriorTable.read(d)
    assert len(t2) == len(t)
    assert t2.signature_genes("r_ifng") == t.signature_genes("r_ifng")
    pd.testing.assert_frame_equal(t2.to_wide(), t.to_wide(), check_dtype=False)


def test_write_refuses_invalid():
    t = make_table()
    t.interactions.loc[0, "species"] = "zebrafish"
    with tempfile.TemporaryDirectory() as d:
        try:
            t.write(d)
        except PriorValidationError as e:
            assert "species" in str(e)
        else:
            raise AssertionError("write() should refuse an invalid table")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {name}: {exc!r}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
