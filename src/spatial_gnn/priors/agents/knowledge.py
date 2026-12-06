"""
Knowledge sources the agents query, and the deterministic checks rely on:
PubMed (NCBI E-utilities, ledgered), Cell Ontology, and MGI gene symbols.
"""
from __future__ import annotations

import re
import time
import unicodedata
import xml.etree.ElementTree as ET
from collections import defaultdict

EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
TOOL_NAME = "spatialprop_priors"


# ---------------------------------------------------------------------------
# PubMed
# ---------------------------------------------------------------------------

class PubMed:
    """
    PubMed search and abstract retrieval through the ledger (so replays are offline).

    Arguments:
        ledger [Ledger]
        api_key [str or None] - optional NCBI API key (raises the rate limit)
        session [requests.Session or None]
        min_interval [float] - seconds between live requests (NCBI allows 3/s without a key)
    """

    def __init__(self, ledger, api_key=None, session=None, min_interval=0.4):
        self.ledger = ledger
        self.api_key = api_key
        self._session = session
        self.min_interval = min_interval
        self._last = 0.0

    @property
    def session(self):
        if self._session is None:
            import requests
            self._session = requests.Session()
        return self._session

    def _get(self, endpoint, params):
        def call():
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            p = dict(params, tool=TOOL_NAME)
            if self.api_key:
                p["api_key"] = self.api_key
            r = self.session.get(f"{EUTILS}/{endpoint}", params=p, timeout=60)
            self._last = time.time()
            r.raise_for_status()
            return {"text": r.text}

        resp, _ = self.ledger.get_or_call("pubmed", {"endpoint": endpoint, "params": params}, call)
        return resp["text"]

    def search(self, query, max_results=20):
        import json
        text = self._get("esearch.fcgi", {"db": "pubmed", "term": query, "retmax": int(max_results),
                                          "retmode": "json", "sort": "relevance"})
        return json.loads(text)["esearchresult"].get("idlist", [])

    def fetch(self, pmids):
        """Return {pmid: {"title", "abstract", "year", "journal"}} for PMIDs that exist."""
        pmids = sorted({str(p).strip() for p in pmids if str(p).strip().isdigit()})
        if not pmids:
            return {}
        text = self._get("efetch.fcgi", {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml"})
        return parse_pubmed_xml(text)


    def fulltext(self, pmid):
        """
        Open-access full text from PMC (BioC API). Returns {"available": bool, "pmcid", "license",
        "passages": [{"section", "text"}]} with reference/methods/boilerplate sections removed.
        """
        pmid = str(pmid).strip()
        if not pmid.isdigit():
            return {"available": False}

        def call():
            wait = self.min_interval - (time.time() - self._last)
            if wait > 0:
                time.sleep(wait)
            r = self.session.get(f"{BIOC}/BioC_json/{pmid}/unicode", params={}, timeout=120)
            self._last = time.time()
            if r.status_code == 404:
                return {"text": ""}
            r.raise_for_status()
            return {"text": r.text}

        resp, _ = self.ledger.get_or_call("bioc", {"pmid": pmid}, call)
        return parse_bioc(resp["text"])


BIOC = "https://www.ncbi.nlm.nih.gov/research/bionlp/RESTful/pmcoa.cgi"
FULLTEXT_SECTIONS = ("TITLE", "ABSTRACT", "INTRO", "RESULTS", "FIG", "TABLE", "DISCUSS", "CONCL")


def parse_bioc(text):
    import json
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {"available": False}  # BioC answers non-OA articles with an HTML error page
    data = data[0] if isinstance(data, list) else data
    docs = data.get("documents") or []
    if not docs:
        return {"available": False}
    passages, license_text = [], ""
    for p in docs[0].get("passages", []):
        infons = p.get("infons", {})
        license_text = license_text or infons.get("license", "")
        sec = infons.get("section_type", "")
        body = (p.get("text") or "").strip()
        if sec in FULLTEXT_SECTIONS and body:
            passages.append({"section": sec, "text": body})
    return {"available": bool(passages), "pmcid": f"PMC{docs[0].get('id', '')}",
            "license": " ".join(license_text.split()), "passages": passages}


def parse_pubmed_xml(text):
    out = {}
    root = ET.fromstring(text)
    for art in root.iter("PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID")
        if not pmid:
            continue
        title = "".join(art.find(".//ArticleTitle").itertext()) if art.find(".//ArticleTitle") is not None else ""
        parts = []
        for ab in art.findall(".//Abstract/AbstractText"):
            label = ab.get("Label")
            body = "".join(ab.itertext()).strip()
            parts.append(f"{label}: {body}" if label else body)
        out[pmid] = {
            "title": title.strip(),
            "abstract": "\n".join(parts),
            "year": art.findtext(".//PubDate/Year") or art.findtext(".//PubDate/MedlineDate") or "",
            "journal": art.findtext(".//Journal/Title") or "",
        }
    return out


def normalize_text(s):
    """Normalization used for verbatim-quote checks (case, unicode, whitespace, dashes)."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"[‐-―−]", "-", s)
    s = re.sub(r"[‘’]", "'", s)
    s = re.sub(r"[“”]", '"', s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# Cell Ontology
# ---------------------------------------------------------------------------

class CellOntology:
    """Cell Ontology (cl-basic.obo): ID validation, name/synonym search, ancestors."""

    def __init__(self, obo_path):
        self.terms = {}
        self.version = None
        cur = None
        with open(obo_path) as f:
            for line in f:
                line = line.rstrip("\n")
                if line.startswith("data-version:"):
                    self.version = line.split(":", 1)[1].strip()
                if line == "[Term]":
                    cur = {"is_a": [], "synonyms": [], "obsolete": False, "name": ""}
                    continue
                if line.startswith("["):
                    cur = None
                    continue
                if cur is None or not line:
                    continue
                tag, _, value = line.partition(": ")
                if tag == "id":
                    if value.startswith("CL:"):
                        self.terms[value] = cur
                    else:
                        cur = None
                elif tag == "name":
                    cur["name"] = value
                elif tag == "is_a" and value.startswith("CL:"):
                    cur["is_a"].append(value.split()[0])
                elif tag == "synonym" and ("EXACT" in value or "RELATED" in value):
                    m = re.match(r'"(.*)"', value)
                    if m:
                        cur["synonyms"].append(m.group(1))
                elif tag == "is_obsolete" and value == "true":
                    cur["obsolete"] = True
        self._index = defaultdict(set)
        for cid, t in self.terms.items():
            if t["obsolete"]:
                continue
            for label in [t["name"], *t["synonyms"]]:
                self._index[normalize_text(label)].add(cid)

    def is_valid(self, cl_id):
        t = self.terms.get(cl_id)
        return t is not None and not t["obsolete"]

    def name(self, cl_id):
        t = self.terms.get(cl_id)
        return t["name"] if t else None

    def search(self, query, limit=8):
        """Exact name/synonym matches first, then substring matches."""
        q = normalize_text(query)
        exact = sorted(self._index.get(q, set()))
        partial = sorted({cid for label, ids in self._index.items() if q in label for cid in ids} - set(exact))
        hits = (exact + partial)[:limit]
        return [{"id": cid, "name": self.terms[cid]["name"], "exact": cid in exact} for cid in hits]

    def ancestors(self, cl_id):
        out, stack = set(), [cl_id]
        while stack:
            for p in self.terms.get(stack.pop(), {}).get("is_a", []):
                if p not in out:
                    out.add(p)
                    stack.append(p)
        return out


# ---------------------------------------------------------------------------
# MGI gene symbols
# ---------------------------------------------------------------------------

class GeneSymbols:
    """Official mouse gene symbols and synonym -> symbol mapping from MGI MRK_List2.rpt."""

    def __init__(self, mrk_list_path):
        self.official = set()
        self._by_upper = {}
        synonyms = defaultdict(set)
        with open(mrk_list_path) as f:
            header = f.readline().rstrip("\n").split("\t")
            i_sym, i_status = header.index("Marker Symbol"), header.index("Status")
            i_type, i_syn = header.index("Marker Type"), header.index("Marker Synonyms (pipe-separated)")
            for line in f:
                c = line.rstrip("\n").split("\t")
                if len(c) <= i_syn or c[i_status] != "O" or c[i_type] != "Gene":
                    continue
                sym = c[i_sym]
                self.official.add(sym)
                self._by_upper[sym.upper()] = sym
                for s in filter(None, c[i_syn].split("|")):
                    synonyms[s.upper()].add(sym)
        # a synonym is usable only if it is unambiguous and not itself another gene's symbol
        self._synonym = {s: next(iter(t)) for s, t in synonyms.items() if len(t) == 1 and s not in self._by_upper}

    def resolve(self, symbol):
        """Return (official_symbol or None, how) with how in {"official", "case", "synonym", "unknown"}."""
        s = (symbol or "").strip()
        if s in self.official:
            return s, "official"
        up = s.upper()
        if up in self._by_upper:
            return self._by_upper[up], "case"
        if up in self._synonym:
            return self._synonym[up], "synonym"
        return None, "unknown"
