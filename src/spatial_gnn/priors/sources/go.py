"""
Gene Ontology source for the causal prior table.

Rebuilds CausalInteractionBench-style production/response gene signatures from
GO Biological Process terms and turns them into PriorTable rows. GO carries no
cell-type information, so sender and receiver are the Cell Ontology root
(ANY_CELL) and rows are tagged ``evidence_type="go_annotation"``.

Gene-set rule (reverse-engineered from CausalInteractionBench; on the 2025-07-22
GO release it reproduces the published pairs with a mean Jaccard of 0.94):
    a gene belongs to a signal's production (response) set if it has a non-NOT
    MGI annotation, with any evidence code, to one of the signal's production
    (response) GO terms or to any ``is_a`` descendant of those terms.

Inputs (downloaded separately; never a training dataset):
    go-basic.obo   https://current.geneontology.org/ontology/go-basic.obo
    mgi.gaf.gz     https://current.geneontology.org/annotations/mgi.gaf.gz
    term table     CausalInteractionBench go_ids_dataframe.csv
                   (columns: signal name [index], Production, Response; GO IDs comma-separated)
"""
from __future__ import annotations

import gzip
import os
import re
from collections import defaultdict

import pandas as pd

from spatial_gnn.priors.schema import ANY_CELL, PriorTable, make_interaction_id

GO_ID = re.compile(r"GO:\d{7}")

OVERLAP_POLICIES = ("drop_both", "keep_in_production", "keep_in_response")

DEFAULT_FAMILY_OVERRIDES = os.path.join(os.path.dirname(__file__), "..", "resources", "go_family_overrides.tsv")


def load_family_overrides(path=DEFAULT_FAMILY_OVERRIDES):
    """Read a signal_name -> signal_family override table (TSV, '#' comments allowed)."""
    df = pd.read_csv(path, sep="\t", comment="#")
    return dict(zip(df["signal_name"], df["signal_family"]))


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def load_go_ontology(obo_path):
    """
    Minimal go-basic.obo parser.

    Returns:
        terms [dict] - GO ID -> {"name", "namespace", "is_a" (list), "obsolete" (bool),
                       "replaced_by" (list), "consider" (list)}; merged terms' alt_ids are also
                       keys and map to the primary term's record (with "primary" set)
        version [str] - the file's data-version (e.g. "releases/2026-07-26")
    """
    terms, version, cur = {}, None, None
    with open(obo_path) as f:
        for line in f:
            line = line.rstrip("\n")
            if line.startswith("data-version:"):
                version = line.split(":", 1)[1].strip()
            if line == "[Term]":
                cur = {"is_a": [], "obsolete": False, "replaced_by": [], "consider": [], "alt_ids": []}
                continue
            if line.startswith("["):  # [Typedef] etc.
                cur = None
                continue
            if cur is None or not line:
                continue
            tag, _, value = line.partition(": ")
            if tag == "id":
                terms[value] = cur
            elif tag == "name":
                cur["name"] = value
            elif tag == "namespace":
                cur["namespace"] = value
            elif tag == "is_a":
                cur["is_a"].append(value.split()[0])
            elif tag == "is_obsolete" and value == "true":
                cur["obsolete"] = True
            elif tag in ("replaced_by", "consider", "alt_id"):
                cur[tag + "s" if tag == "alt_id" else tag].append(value.split()[0])
    for go_id, t in list(terms.items()):
        t["primary"] = go_id
        for alt in t["alt_ids"]:
            terms.setdefault(alt, t)
    return terms, version


def load_gaf(gaf_path):
    """
    Read a GAF 2.x file (optionally gzipped).

    Returns:
        annotations [pd.DataFrame] - columns symbol, qualifier, go_id, evidence, gene_type
        date [str or None] - the file's date-generated header (the first one: GO's merged
                             mgi.gaf concatenates several files, e.g. GOC, UniProt and PANTHER,
                             each with its own older header)
    """
    opener = gzip.open if str(gaf_path).endswith(".gz") else open
    rows, date = [], None
    with opener(gaf_path, "rt") as f:
        for line in f:
            if line.startswith("!"):
                if date is None and line.startswith("!date-generated:"):
                    date = line.split(":", 1)[1].strip()
                continue
            c = line.rstrip("\n").split("\t")
            rows.append((c[2], c[3], c[4], c[6], c[11]))
    df = pd.DataFrame(rows, columns=["symbol", "qualifier", "go_id", "evidence", "gene_type"])
    return df, date


def read_term_table(path):
    """
    Read a CausalInteractionBench-style term table.

    Returns:
        pd.DataFrame with columns signal_name, production_go, response_go (lists of GO IDs)
    """
    raw = pd.read_csv(path, index_col=0)
    out = pd.DataFrame({
        "signal_name": raw.index.astype(str).str.strip(),
        "production_go": raw["Production"].astype(str).map(GO_ID.findall).values,
        "response_go": raw["Response"].astype(str).map(GO_ID.findall).values,
    })
    return out.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Gene sets
# ---------------------------------------------------------------------------

class GOAnnotator:
    """
    Maps GO terms to mouse genes, propagating annotations down ``is_a`` descendants.

    Arguments:
        terms [dict] - output of load_go_ontology
        annotations [pd.DataFrame] - output of load_gaf
        evidence_codes [set or None] - keep only these evidence codes (None = all)
        gene_types [set or None] - keep only these gene types, e.g. {"protein"} (None = all)
    """

    def __init__(self, terms, annotations, evidence_codes=None, gene_types=None):
        self.terms = terms
        ann = annotations[~annotations["qualifier"].str.contains("NOT", na=False)]
        if evidence_codes is not None:
            ann = ann[ann["evidence"].isin(evidence_codes)]
        if gene_types is not None:
            ann = ann[ann["gene_type"].isin(gene_types)]
        self.term_to_genes = ann.groupby("go_id")["symbol"].agg(set).to_dict()
        self.children = defaultdict(set)
        for go_id, t in terms.items():
            if go_id != t["primary"]:
                continue  # alt_id alias of a primary term
            for parent in t["is_a"]:
                self.children[parent].add(go_id)
        self._desc_cache = {}

    def descendants(self, go_id):
        """go_id plus all of its is_a descendants."""
        if go_id not in self._desc_cache:
            out, stack = {go_id}, [go_id]
            while stack:
                for child in self.children.get(stack.pop(), ()):
                    if child not in out:
                        out.add(child)
                        stack.append(child)
            self._desc_cache[go_id] = out
        return self._desc_cache[go_id]

    def genes(self, go_ids):
        genes = set()
        for go_id in go_ids:
            for d in self.descendants(go_id):
                genes |= self.term_to_genes.get(d, set())
        return genes

    def resolve(self, go_ids):
        """
        Map GO IDs to current primary IDs: merged IDs (alt_id) -> primary term, obsolete terms ->
        their replaced_by term. Obsolete terms without a replacement and unknown IDs are dropped.

        Returns:
            resolved [list], changes [list of "old>new"], unresolved [list of "id(reason)"]
        """
        resolved, changes, unresolved = [], [], []
        for g in go_ids:
            t = self.terms.get(g)
            if t is None:
                unresolved.append(f"{g}(unknown)")
                continue
            new = t["primary"]
            if t["obsolete"]:
                if not t["replaced_by"]:
                    unresolved.append(f"{g}(obsolete)")
                    continue
                new = self.terms[t["replaced_by"][0]]["primary"] if t["replaced_by"][0] in self.terms else None
                if new is None:
                    unresolved.append(f"{g}(obsolete)")
                    continue
            if new != g:
                changes.append(f"{g}>{new}")
            if new not in resolved:
                resolved.append(new)
        return resolved, changes, unresolved


def resolve_overlap(production, response, policy="drop_both"):
    """
    Remove genes shared by the production and response sets (the schema forbids shared
    genes because they make the causal direction ambiguous).

    Returns:
        production [set], response [set], shared [set]
    """
    if policy not in OVERLAP_POLICIES:
        raise ValueError(f"overlap policy must be one of {OVERLAP_POLICIES}")
    shared = production & response
    if policy == "drop_both":
        return production - shared, response - shared, shared
    if policy == "keep_in_production":
        return production, response - shared, shared
    return production - shared, response, shared


# ---------------------------------------------------------------------------
# Signal families (for leakage-free train/eval splits)
# ---------------------------------------------------------------------------

def find_broader_signals(signal_terms, annotator):
    """
    Use the GO hierarchy to find, for each signal, the broader signals that subsume it.
    Signal A is broader than B if all of B's production terms are A's terms or their is_a
    descendants, or the same holds for the response terms (e.g. "cytokine" is broader
    than "interleukin-6" because "response to interleukin-6" is_a "response to cytokine").

    Arguments:
        signal_terms [dict] - signal_name -> (production GO IDs, response GO IDs), resolved
        annotator [GOAnnotator]

    Returns:
        dict signal_name -> sorted list of broader signal names
    """
    closure = {}
    for name, (prod, resp) in signal_terms.items():
        closure[name] = tuple(set().union(*(annotator.descendants(g) for g in side)) if side else set()
                              for side in (prod, resp))
    broader = {name: [] for name in signal_terms}
    for a, (a_prod, a_resp) in closure.items():
        for b, (b_prod, b_resp) in signal_terms.items():
            if a == b or set(b_prod) | set(b_resp) == set(signal_terms[a][0]) | set(signal_terms[a][1]):
                continue
            if (b_prod and set(b_prod) <= a_prod) or (b_resp and set(b_resp) <= a_resp):
                broader[b].append(a)
    return {n: sorted(v) for n, v in broader.items()}


def assign_signal_families(gene_sets, broader=None, threshold=0.5, min_umbrella_size=2, overrides=None):
    """
    Group near-duplicate signals into families so they are split together
    (e.g. "type I interferon" and "interferon-alpha").

    Umbrella signals, i.e. signals that are broader than at least ``min_umbrella_size`` other
    signals (e.g. "cytokine", "lipid", "hormone"), would chain unrelated signals into one giant
    family, so they are left out of clustering and each gets its own family ``umbrella_<name>``.
    Leakage through umbrellas is handled at split time with the ``broader_signals`` column
    (see PriorTable.family_split).

    Among the remaining signals, two are linked if the overlap coefficient
    |A & B| / min(|A|, |B|) is at least ``threshold`` for both the production and the response
    sets, or if one is broader than the other. Families are the connected components, named
    after the member with the most genes.

    Arguments:
        gene_sets [dict] - signal_name -> (production set, response set)
        broader [dict or None] - output of find_broader_signals
        threshold [float] - overlap-coefficient cutoff in (0, 1]
        min_umbrella_size [int] - how many narrower signals make a signal an umbrella
        overrides [dict or None] - signal_name -> family name; applied last

    Returns:
        families [dict] - signal_name -> family name
        umbrellas [set] - names of umbrella signals
    """
    broader = broader or {}
    n_narrower = defaultdict(int)
    for name, parents in broader.items():
        if name in gene_sets:
            for p in parents:
                n_narrower[p] += 1
    umbrellas = {n for n in gene_sets if n_narrower[n] >= min_umbrella_size}
    names = sorted(n for n in gene_sets if n not in umbrellas)
    parent = {n: n for n in names}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def overlap(a, b):
        return len(a & b) / min(len(a), len(b)) if a and b else 0.0

    for i, a in enumerate(names):
        pa, ra = gene_sets[a]
        for b in names[i + 1:]:
            pb, rb = gene_sets[b]
            nested = b in broader.get(a, ()) or a in broader.get(b, ())
            if nested or (overlap(pa, pb) >= threshold and overlap(ra, rb) >= threshold):
                parent[find(a)] = find(b)

    components = defaultdict(list)
    for n in names:
        components[find(n)].append(n)

    families = {u: f"umbrella_{_slug(u)}" for u in umbrellas}
    for members in components.values():
        head = max(members, key=lambda n: (len(gene_sets[n][0]) + len(gene_sets[n][1]), n))
        for n in members:
            families[n] = _slug(head)
    for n, fam in (overrides or {}).items():
        if n in families:
            families[n] = fam
    return families, umbrellas


def _slug(name):
    return re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")


# ---------------------------------------------------------------------------
# Build
# ---------------------------------------------------------------------------

def build_go_prior_table(
    term_table,
    terms,
    annotations,
    go_version=None,
    gaf_date=None,
    overlap_policy="drop_both",
    min_production_genes=1,
    min_response_genes=1,
    max_genes=None,
    family_threshold=0.5,
    family_overrides=None,
    confidence=0.5,
    evidence_codes=None,
    gene_types=None,
):
    """
    Build GO-derived PriorTable rows (ANY_CELL -> ANY_CELL).

    Arguments:
        term_table [pd.DataFrame] - output of read_term_table
        terms, annotations - outputs of load_go_ontology / load_gaf
        go_version, gaf_date [str] - recorded in provenance
        overlap_policy [str] - how to handle genes in both production and response sets
        min_production_genes, min_response_genes [int] - drop signals below these sizes
            (after overlap removal); the defaults reproduce CausalInteractionBench's
            "both sides non-empty" filter
        max_genes [int or None] - drop signals whose production or response set is larger
            (very broad umbrella terms such as "cytokine")
        family_threshold [float] - see assign_signal_families
        family_overrides [dict or None] - manual signal -> family assignments
        confidence [float] - confidence assigned to every GO row
        evidence_codes, gene_types - optional annotation filters (see GOAnnotator)

    Returns:
        table [PriorTable]
        report [pd.DataFrame] - one row per input signal: sizes, shared genes, kept/dropped and why
    """
    annotator = GOAnnotator(terms, annotations, evidence_codes=evidence_codes, gene_types=gene_types)
    provenance = ";".join(x for x in [f"GO {go_version}" if go_version else None,
                                      f"MGI GAF {gaf_date}" if gaf_date else None] if x)

    report_rows, kept = [], {}
    for row in term_table.itertuples(index=False):
        prod_go, prod_changes, prod_unres = annotator.resolve(row.production_go)
        resp_go, resp_changes, resp_unres = annotator.resolve(row.response_go)
        prod_raw = annotator.genes(prod_go)
        resp_raw = annotator.genes(resp_go)
        prod, resp, shared = resolve_overlap(prod_raw, resp_raw, overlap_policy)

        reason = None
        if len(prod) < min_production_genes or len(resp) < min_response_genes:
            reason = "too_few_genes"
        elif max_genes is not None and (len(prod) > max_genes or len(resp) > max_genes):
            reason = "too_many_genes"

        report_rows.append({
            "signal_name": row.signal_name,
            "n_production_raw": len(prod_raw),
            "n_response_raw": len(resp_raw),
            "n_shared_removed": len(shared),
            "n_production": len(prod),
            "n_response": len(resp),
            "shared_genes": ",".join(sorted(shared)),
            "go_id_changes": ",".join(prod_changes + resp_changes),
            "unresolved_go_ids": ",".join(prod_unres + resp_unres),
            "kept": reason is None,
            "drop_reason": reason or "",
        })
        if reason is None:
            kept[row.signal_name] = (prod, resp, prod_go, resp_go)

    broader = find_broader_signals({n: (v[2], v[3]) for n, v in kept.items()}, annotator)
    families, umbrellas = assign_signal_families(
        {n: v[:2] for n, v in kept.items()}, broader=broader,
        threshold=family_threshold, overrides=family_overrides,
    )

    interactions, signatures = [], []
    for name, (prod, resp, prod_go, resp_go) in kept.items():
        slug = _slug(name)
        send_id, recv_id = f"go_{slug}__production", f"go_{slug}__response"
        interactions.append({
            "interaction_id": make_interaction_id(f"go_{slug}", ANY_CELL, ANY_CELL),
            "signal_name": name,
            "signal_family": families[name],
            "sender_celltype": ANY_CELL,
            "receiver_celltype": ANY_CELL,
            "sender_signature_id": send_id,
            "receiver_signature_id": recv_id,
            "mode": "unknown",
            "effect_sign": "+",
            "evidence_type": "go_annotation",
            "confidence": confidence,
            "species": "mouse",
            "sources": ";".join(x for x in [
                "production:" + ",".join(prod_go),
                "response:" + ",".join(resp_go),
                provenance,
            ] if x),
            "broader_signals": ";".join(broader.get(name, [])),
            "sender_celltype_name": "cell",
            "receiver_celltype_name": "cell",
        })
        signatures += [{"signature_id": send_id, "gene": g, "role": "production"} for g in sorted(prod)]
        signatures += [{"signature_id": recv_id, "gene": g, "role": "response"} for g in sorted(resp)]

    table = PriorTable(pd.DataFrame(interactions), pd.DataFrame(signatures))
    report = pd.DataFrame(report_rows)
    report["signal_family"] = report["signal_name"].map(families).fillna("")
    report["is_umbrella"] = report["signal_name"].isin(umbrellas)
    report["broader_signals"] = report["signal_name"].map(lambda n: ";".join(broader.get(n, [])))
    return table, report


def compare_with_reference_pairs(term_table, annotator, pairs_dir):
    """
    Compare rebuilt (pre-overlap-removal) gene sets with CausalInteractionBench pair files
    (``production_<term>.csv`` / ``response_<term>.csv``, one gene per line, no header).

    Returns:
        pd.DataFrame with one row per (signal, side): n_reference, n_rebuilt, jaccard
    """
    rows = []
    for row in term_table.itertuples(index=False):
        key = re.sub(r"[ \-]", "_", row.signal_name)
        for side, go_ids in [("production", row.production_go), ("response", row.response_go)]:
            path = os.path.join(pairs_dir, f"{side}_{key}.csv")
            if not os.path.exists(path):
                continue
            ref = set(pd.read_csv(path, header=None)[0].astype(str))
            rebuilt = annotator.genes(annotator.resolve(go_ids)[0])
            union = ref | rebuilt
            rows.append({
                "signal_name": row.signal_name, "side": side,
                "n_reference": len(ref), "n_rebuilt": len(rebuilt),
                "jaccard": len(ref & rebuilt) / len(union) if union else 1.0,
            })
    return pd.DataFrame(rows)
