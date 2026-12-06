"""
Schema for the causal prior knowledge base (Layer A).

The prior table is dataset-independent: it describes causal cell-cell signaling
(sender cell type --signal--> receiver cell type) using ontology IDs and gene
symbols. It is never built from a training dataset; mapping onto a dataset's
gene panel and cell-type labels happens in a separate adapter layer.

The data is stored as two normalized tables:

``interactions``  one row per causal claim (signal, sender, receiver, context)
``signatures``    one row per (signature_id, gene) with role/weight/direction

``PriorTable.to_wide()`` produces the readable 5-column view:
signal_name | sender_celltype | sender_signal | receiver_celltype | receiver_signal

See docs/causal_priors_design.md for the full design.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

SCHEMA_VERSION = "0.1.0"

# ---------------------------------------------------------------------------
# Controlled vocabularies
# ---------------------------------------------------------------------------

ANY_CELL = "CL:0000000"  # Cell Ontology root ("cell"), the wildcard

# "production" is the generic sender role for genes annotated to producing/secreting a signal
# (e.g. GO "X production" terms), which are mostly regulators rather than ligands or enzymes.
SENDER_ROLES = frozenset({"ligand", "biosynthesis", "production"})
RECEIVER_ROLES = frozenset({"receptor", "response"})
ROLES = SENDER_ROLES | RECEIVER_ROLES

MODES = frozenset({"secreted", "contact", "ecm", "unknown"})
SIGNS = frozenset({"+", "-", "unknown"})
DIRECTIONS = frozenset({"+", "-"})
EVIDENCE_TYPES = frozenset({"perturbation", "curated_db", "go_annotation", "literature", "inferred"})
SPECIES = frozenset({"mouse", "human"})

CL_PATTERN = re.compile(r"^CL:\d{7}$")
UBERON_PATTERN = re.compile(r"^UBERON:\d{7}$")

# ---------------------------------------------------------------------------
# Column definitions
# ---------------------------------------------------------------------------

INTERACTION_REQUIRED = [
    "interaction_id",
    "signal_name",
    "signal_family",
    "sender_celltype",
    "receiver_celltype",
    "sender_signature_id",
    "receiver_signature_id",
    "mode",
    "effect_sign",
    "evidence_type",
    "confidence",
    "species",
    "sources",
]
INTERACTION_OPTIONAL = [
    "context",                  # UBERON tissue ID; empty = general
    "broader_signals",          # ";"-separated signal_names that subsume this one (e.g. IL6 -> cytokine)
    "sender_celltype_name",     # human-readable CL label (informational)
    "receiver_celltype_name",
    "notes",
]
INTERACTION_COLUMNS = INTERACTION_REQUIRED + INTERACTION_OPTIONAL

SIGNATURE_REQUIRED = ["signature_id", "gene", "role"]
SIGNATURE_OPTIONAL = [
    "weight",     # empty = unweighted set membership (treated as 1.0)
    "direction",  # "+", "-" or empty
]
SIGNATURE_COLUMNS = SIGNATURE_REQUIRED + SIGNATURE_OPTIONAL

# Natural key: at most one row per (signal, sender, receiver, context, species).
# Sources that make the same claim are merged upstream, unioning their provenance.
INTERACTION_KEY = ["signal_name", "sender_celltype", "receiver_celltype", "context", "species"]

WIDE_COLUMNS = ["signal_name", "sender_celltype", "sender_signal", "receiver_celltype", "receiver_signal"]


def make_interaction_id(signal_name, sender_celltype, receiver_celltype, context=None):
    """Deterministic interaction ID, e.g. ``IFNG__CL:0000084__CL:0000129``."""
    parts = [str(signal_name).strip().replace(" ", "_"), sender_celltype, receiver_celltype]
    if _present(context):
        parts.append(context)
    return "__".join(parts)


def _present(value):
    """True if a cell holds a real value (not None/NaN/empty string)."""
    if value is None:
        return False
    if isinstance(value, float) and np.isnan(value):
        return False
    return str(value).strip() != ""


# ---------------------------------------------------------------------------
# Validation report
# ---------------------------------------------------------------------------

@dataclass
class ValidationReport:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    @property
    def ok(self):
        return len(self.errors) == 0

    def error(self, msg):
        self.errors.append(msg)

    def warn(self, msg):
        self.warnings.append(msg)

    def __str__(self):
        lines = [f"ValidationReport: {len(self.errors)} error(s), {len(self.warnings)} warning(s)"]
        lines += [f"  ERROR: {e}" for e in self.errors]
        lines += [f"  WARN:  {w}" for w in self.warnings]
        return "\n".join(lines)


class PriorValidationError(ValueError):
    def __init__(self, report):
        super().__init__(str(report))
        self.report = report


# ---------------------------------------------------------------------------
# PriorTable
# ---------------------------------------------------------------------------

class PriorTable:
    """
    Container for the causal prior knowledge base.

    Arguments:
        interactions [pd.DataFrame] - one row per causal interaction (INTERACTION_COLUMNS)
        signatures [pd.DataFrame] - one row per (signature_id, gene) (SIGNATURE_COLUMNS)
        min_signature_size [int] - receiver signatures smaller than this produce a warning
        max_signature_size [int] - signatures larger than this produce a warning (likely nonspecific)
    """

    def __init__(self, interactions, signatures, min_signature_size=2, max_signature_size=500):
        self.interactions = self._normalize(interactions, INTERACTION_COLUMNS)
        self.signatures = self._normalize(signatures, SIGNATURE_COLUMNS)
        self.min_signature_size = min_signature_size
        self.max_signature_size = max_signature_size

    @staticmethod
    def _normalize(df, columns):
        df = pd.DataFrame(df).copy()
        for col in columns:
            if col not in df.columns:
                df[col] = np.nan
        extra = [c for c in df.columns if c not in columns]
        return df[columns + extra].reset_index(drop=True)

    def __len__(self):
        return len(self.interactions)

    def __repr__(self):
        return (f"PriorTable({len(self.interactions)} interactions, "
                f"{self.signatures['signature_id'].nunique()} signatures, "
                f"{len(self.signatures)} signature genes)")

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validate(self):
        """Check schema, vocabularies, referential integrity and biological QC rules."""
        report = ValidationReport()
        self._validate_interactions(report)
        self._validate_signatures(report)
        self._validate_links(report)
        return report

    def raise_if_invalid(self):
        report = self.validate()
        if not report.ok:
            raise PriorValidationError(report)
        return report

    def _validate_interactions(self, report):
        df = self.interactions

        for col in INTERACTION_REQUIRED:
            missing = ~df[col].map(_present)
            if missing.any():
                report.error(f"interactions.{col}: {int(missing.sum())} missing value(s) "
                             f"(rows {_head(df.index[missing])})")

        dup = df["interaction_id"].duplicated(keep=False) & df["interaction_id"].map(_present)
        if dup.any():
            report.error(f"interactions.interaction_id: duplicate IDs {_head(df.loc[dup, 'interaction_id'].unique())}")

        key = df[INTERACTION_KEY].fillna("")
        dup_key = key.duplicated(keep=False)
        if dup_key.any():
            report.error(f"interactions: {int(dup_key.sum())} rows share (signal_name, sender, receiver, context, species); "
                         f"merge them and union their sources (rows {_head(df.index[dup_key])})")

        self._check_vocab(report, df, "interactions", "mode", MODES)
        self._check_vocab(report, df, "interactions", "effect_sign", SIGNS)
        self._check_vocab(report, df, "interactions", "evidence_type", EVIDENCE_TYPES)
        self._check_vocab(report, df, "interactions", "species", SPECIES)

        for col in ["sender_celltype", "receiver_celltype"]:
            vals = df[col][df[col].map(_present)].astype(str)
            bad = vals[~vals.str.match(CL_PATTERN)]
            if len(bad):
                report.error(f"interactions.{col}: not Cell Ontology IDs (CL:#######): {_head(bad.unique())}")

        ctx = df["context"][df["context"].map(_present)].astype(str)
        bad_ctx = ctx[~ctx.str.match(UBERON_PATTERN)]
        if len(bad_ctx):
            report.error(f"interactions.context: not UBERON IDs (UBERON:#######): {_head(bad_ctx.unique())}")

        conf = pd.to_numeric(df["confidence"], errors="coerce")
        bad_conf = df["confidence"].map(_present) & (conf.isna() | (conf < 0) | (conf > 1))
        if bad_conf.any():
            report.error(f"interactions.confidence: must be a number in [0, 1] (rows {_head(df.index[bad_conf])})")

        same_sig = (df["sender_signature_id"] == df["receiver_signature_id"]) & df["sender_signature_id"].map(_present)
        if same_sig.any():
            report.error(f"interactions: sender and receiver use the same signature (rows {_head(df.index[same_sig])})")

    def _validate_signatures(self, report):
        df = self.signatures

        for col in SIGNATURE_REQUIRED:
            missing = ~df[col].map(_present)
            if missing.any():
                report.error(f"signatures.{col}: {int(missing.sum())} missing value(s) (rows {_head(df.index[missing])})")

        dup = df.duplicated(subset=["signature_id", "gene"], keep=False)
        if dup.any():
            report.error(f"signatures: duplicate (signature_id, gene) pairs "
                         f"{_head(df.loc[dup, ['signature_id', 'gene']].drop_duplicates().itertuples(index=False, name=None))}")

        self._check_vocab(report, df, "signatures", "role", ROLES)
        self._check_vocab(report, df, "signatures", "direction", DIRECTIONS)

        weights = pd.to_numeric(df["weight"], errors="coerce")
        bad_w = df["weight"].map(_present) & (weights.isna() | (weights < 0))
        if bad_w.any():
            report.error(f"signatures.weight: must be a non-negative number or empty (rows {_head(df.index[bad_w])})")

        # mixing sender roles and receiver roles inside one signature is not allowed
        roles = df[df["role"].isin(ROLES)].groupby("signature_id")["role"].agg(set)
        mixed = [sid for sid, rs in roles.items() if (rs & SENDER_ROLES) and (rs & RECEIVER_ROLES)]
        if mixed:
            report.error(f"signatures: mix sender roles {sorted(SENDER_ROLES)} and receiver roles "
                         f"{sorted(RECEIVER_ROLES)}: {_head(mixed)}")

        # within one role, mixing weighted and unweighted genes is ambiguous (missing weight = 1.0
        # next to e.g. 0.05). Mixing across roles is normal: unweighted receptors + weighted responses.
        has_w = df.assign(_w=df["weight"].map(_present)).groupby(["signature_id", "role"])["_w"].agg(["any", "all"])
        partial = [f"{sid}/{role}" for sid, role in has_w.index[has_w["any"] & ~has_w["all"]]]
        if partial:
            report.warn(f"signatures: only partially weighted within a role (missing weights will be treated as 1.0): "
                        f"{_head(partial)}")

        sizes = df.groupby("signature_id")["gene"].nunique()
        large = sizes[sizes > self.max_signature_size]
        if len(large):
            report.warn(f"signatures: {len(large)} signature(s) with > {self.max_signature_size} genes "
                        f"(likely nonspecific): {_head(large.index)}")

    def _validate_links(self, report):
        inter, sig = self.interactions, self.signatures
        known = set(sig["signature_id"].dropna())

        for side, allowed in [("sender", SENDER_ROLES), ("receiver", RECEIVER_ROLES)]:
            col = f"{side}_signature_id"
            ids = inter[col][inter[col].map(_present)]
            dangling = sorted(set(ids) - known)
            if dangling:
                report.error(f"interactions.{col}: references unknown signatures {_head(dangling)}")

            used = sig[sig["signature_id"].isin(set(ids))]
            wrong = used[used["role"].isin(ROLES) & ~used["role"].isin(allowed)]
            if len(wrong):
                report.error(f"signatures used as {side} contain non-{side} roles "
                             f"(allowed: {sorted(allowed)}): {_head(wrong['signature_id'].unique())}")

        both = set(inter["sender_signature_id"].dropna()) & set(inter["receiver_signature_id"].dropna())
        if both:
            report.error(f"signatures used on both sender and receiver side: {_head(sorted(both))}")

        # receiver signals are readouts and need enough genes to be measurable; a lone sender
        # ligand (e.g. Ifng) is legitimate, so the minimum size applies to receivers only
        sizes = sig.groupby("signature_id")["gene"].nunique()
        recv_ids = set(inter["receiver_signature_id"].dropna())
        small = sizes[(sizes < self.min_signature_size) & sizes.index.isin(recv_ids)]
        if len(small):
            report.warn(f"signatures: {len(small)} receiver signature(s) with < {self.min_signature_size} genes: "
                        f"{_head(small.index)}")

        unused = sorted(known - set(inter["sender_signature_id"].dropna()) - set(inter["receiver_signature_id"].dropna()))
        if unused:
            report.warn(f"signatures not referenced by any interaction: {_head(unused)}")

        # the sender and receiver signals of a causal claim must not share genes
        genes = sig.groupby("signature_id")["gene"].agg(set).to_dict()
        overlaps = []
        for row in inter.itertuples(index=False):
            s = genes.get(row.sender_signature_id, set())
            r = genes.get(row.receiver_signature_id, set())
            shared = s & r
            if shared:
                overlaps.append(f"{row.interaction_id} ({', '.join(sorted(shared)[:5])})")
        if overlaps:
            report.error(f"interactions with genes shared between sender and receiver signals: {_head(overlaps)}")

    @staticmethod
    def _check_vocab(report, df, table, col, allowed):
        vals = df[col][df[col].map(_present)].astype(str)
        bad = sorted(set(vals) - set(allowed))
        if bad:
            report.error(f"{table}.{col}: invalid values {_head(bad)}; allowed {sorted(allowed)}")

    # ------------------------------------------------------------------
    # Access helpers
    # ------------------------------------------------------------------

    def signature_genes(self, signature_id, roles=None):
        """Return {gene: weight} for a signature; unweighted genes get 1.0."""
        sig = self.signatures[self.signatures["signature_id"] == signature_id]
        if roles is not None:
            sig = sig[sig["role"].isin(roles)]
        weights = pd.to_numeric(sig["weight"], errors="coerce").fillna(1.0)
        return dict(zip(sig["gene"], weights))

    def families(self):
        return sorted(self.interactions["signal_family"].dropna().unique())

    def subset(self, mask=None, families=None, exclude_families=None):
        """
        Return a new PriorTable restricted to some interactions (signatures are pruned to match).

        Arguments:
            mask [bool array-like or None] - row mask over self.interactions
            families [iterable or None] - keep only these signal families
            exclude_families [iterable or None] - drop these signal families (e.g. held-out eval families)
        """
        keep = pd.Series(True, index=self.interactions.index)
        if mask is not None:
            keep &= pd.Series(np.asarray(mask, dtype=bool), index=self.interactions.index)
        if families is not None:
            keep &= self.interactions["signal_family"].isin(set(families))
        if exclude_families is not None:
            keep &= ~self.interactions["signal_family"].isin(set(exclude_families))
        inter = self.interactions[keep]
        used = set(inter["sender_signature_id"]) | set(inter["receiver_signature_id"])
        sig = self.signatures[self.signatures["signature_id"].isin(used)]
        return PriorTable(inter, sig, self.min_signature_size, self.max_signature_size)

    def family_split(self, eval_families):
        """
        Leakage-aware train/eval split by signal family.

        eval  = interactions whose signal_family is in ``eval_families``
        train = all other interactions, minus any signal related to an eval signal through
                ``broader_signals`` in either direction (a broader umbrella of an eval signal,
                or a narrower signal of an eval umbrella), since their signatures largely
                contain the eval signatures.

        Returns:
            train [PriorTable], eval [PriorTable], excluded [list of signal_names removed from train]
        """
        eval_families = set(eval_families)
        unknown = eval_families - set(self.interactions["signal_family"])
        if unknown:
            raise ValueError(f"unknown signal families: {sorted(unknown)}")

        inter = self.interactions
        is_eval = inter["signal_family"].isin(eval_families)
        eval_signals = set(inter.loc[is_eval, "signal_name"])
        broader = inter.set_index("signal_name")["broader_signals"].map(
            lambda v: set(str(v).split(";")) if _present(v) else set()).to_dict()

        related = set()
        for sig in eval_signals:
            related |= broader.get(sig, set())                                  # umbrellas above eval
        related |= {s for s, parents in broader.items() if parents & eval_signals}  # signals below eval
        related -= eval_signals

        is_train = ~is_eval & ~inter["signal_name"].isin(related)
        excluded = sorted(set(inter.loc[~is_eval & ~is_train, "signal_name"]))
        return self.subset(mask=is_train), self.subset(mask=is_eval), excluded

    # ------------------------------------------------------------------
    # Export / IO
    # ------------------------------------------------------------------

    def to_wide(self, extra_columns=("signal_family", "evidence_type", "confidence", "sources"), with_weights=True):
        """
        Readable view with Eric's 5 columns (plus optional extras). Gene signatures are
        comma-separated; weighted genes are written as ``gene:weight``.
        """
        def fmt(signature_id):
            sig = self.signatures[self.signatures["signature_id"] == signature_id]
            items = []
            for gene, w in zip(sig["gene"], sig["weight"]):
                if with_weights and _present(w):
                    items.append(f"{gene}:{float(w):g}")
                else:
                    items.append(str(gene))
            return ",".join(items)

        wide = pd.DataFrame({
            "signal_name": self.interactions["signal_name"],
            "sender_celltype": self.interactions["sender_celltype"],
            "sender_signal": self.interactions["sender_signature_id"].map(fmt),
            "receiver_celltype": self.interactions["receiver_celltype"],
            "receiver_signal": self.interactions["receiver_signature_id"].map(fmt),
        })
        for col in extra_columns or ():
            wide[col] = self.interactions[col]
        return wide

    def write(self, out_dir, validate=True):
        """Write interactions.tsv, signatures.tsv and the wide view to ``out_dir``."""
        if validate:
            self.raise_if_invalid()
        os.makedirs(out_dir, exist_ok=True)
        self.interactions.to_csv(os.path.join(out_dir, "interactions.tsv"), sep="\t", index=False)
        self.signatures.to_csv(os.path.join(out_dir, "signatures.tsv"), sep="\t", index=False)
        self.to_wide().to_csv(os.path.join(out_dir, "prior_table_wide.tsv"), sep="\t", index=False)
        with open(os.path.join(out_dir, "SCHEMA_VERSION"), "w") as f:
            f.write(SCHEMA_VERSION + "\n")

    @classmethod
    def read(cls, in_dir, validate=True, **kwargs):
        """Read a table written by ``write``."""
        read = lambda name: pd.read_csv(os.path.join(in_dir, name), sep="\t", dtype=str, keep_default_na=False, na_values=[""])
        table = cls(read("interactions.tsv"), read("signatures.tsv"), **kwargs)
        table.interactions["confidence"] = pd.to_numeric(table.interactions["confidence"], errors="coerce")
        table.signatures["weight"] = pd.to_numeric(table.signatures["weight"], errors="coerce")
        if validate:
            table.raise_if_invalid()
        return table

    @classmethod
    def concat(cls, tables, **kwargs):
        """Stack several PriorTables (e.g. one per source). Does not merge duplicates."""
        tables = list(tables)
        return cls(
            pd.concat([t.interactions for t in tables], ignore_index=True),
            pd.concat([t.signatures for t in tables], ignore_index=True),
            **kwargs,
        )


def _head(items, n=5):
    items = list(items)
    s = ", ".join(str(x) for x in items[:n])
    return f"[{s}{', ...' if len(items) > n else ''}] ({len(items)} total)" if len(items) > n else f"[{s}]"
