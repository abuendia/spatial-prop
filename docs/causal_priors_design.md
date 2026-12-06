# Causal prior table & prior fitting — design (v0 draft)

Goal: move cell–cell causal priors upstream from evaluation (CausalInteractionBench)
into SpatialProp training and prediction.

## Principles

1. **The prior table is dataset-independent.** It is a standalone knowledge base built
   only from ontologies, databases and literature. It never reads a training dataset.
   Mapping onto a dataset (gene panel, cell-type labels) happens in a separate adapter layer.
2. **General first, context-adaptive second.** Rows are tissue-agnostic by default. An
   optional context qualifier and a learned, context-adaptive layer adjust how much each
   prior matters in a given tissue. Mouse brain is the first focus; the perturbational
   datasets are adenocarcinoma (STARseq), liver, etc.
3. **No leakage into the causal benchmark.** Train/eval priors are split by `signal_family`.

## Architecture

```
Layer A  Prior knowledge base   (dataset-agnostic, versioned)
           sources → harmonize (MGI genes, Cell Ontology) → QC → release
Layer B  Dataset adapter        (per dataset)
           dataset labels → CL IDs; signatures ∩ gene panel; coverage report
Layer C  Prior fitting          (training / prediction)
           prior-consistency loss and/or prior-informed message passing,
           with a context-adaptive per-prior weight
```

## Layer A schema

Readable view (Eric's 5 columns):
`signal_name | sender_celltype | sender_signal | receiver_celltype | receiver_signal`.
This is exported from the normalized tables below.

### `interactions`

| column | description |
|---|---|
| `interaction_id` | stable key, e.g. `IFNG__CL:0000084__CL:0000129` |
| `signal_name` | e.g. `IFNG`, `interferon-gamma` |
| `signal_family` | grouping used for train/eval splits, e.g. `interferon` |
| `sender_celltype` | Cell Ontology ID; `CL:0000000` = any cell |
| `receiver_celltype` | Cell Ontology ID; `CL:0000000` = any cell |
| `sender_signature_id` / `receiver_signature_id` | keys into `signatures` |
| `mode` | `secreted` / `contact` / `ecm` / `unknown` |
| `effect_sign` | `+` / `-` / `unknown` |
| `context` | optional UBERON tissue ID; empty = general |
| `evidence_type` | `perturbation` / `curated_db` / `go_annotation` / `literature` / `inferred` |
| `confidence` | 0–1 |
| `species` | `mouse` (human rows allowed, mapped via orthologs) |
| `sources` | `;`-separated provenance (PMIDs, DB name+version, GO IDs) |

### `signatures`

| column | description |
|---|---|
| `signature_id` | key |
| `gene` | MGI symbol (mouse) |
| `role` | sender: `ligand` / `biosynthesis` / `production` (generic, e.g. GO production terms); receiver: `receptor` / `response` |
| `weight` | optional; empty = unweighted gene-set membership (treated as 1.0) |
| `direction` | `+` / `-` / empty |

Weights are optional because they cannot be defined for every source. Weighted sources
(e.g. NicheNet, Immune Dictionary) fill them in; set-only sources (GO, CellChat) leave them empty.

### QC rules
- Sender and receiver signatures of one interaction must not share genes.
- Gene symbols are harmonized to current MGI symbols, and unknown symbols are reported.
- Signatures must have a minimum size, and very large, nonspecific signatures are flagged.
- Duplicate rows (same signal, sender, receiver, context) are merged, unioning their provenance.

## Sources (priority order for v0)

1. GO BP production/response terms (port the CausalInteractionBench pipeline); cell types = wildcard.
2. Ligand–receptor DBs (CellChatDB mouse, OmniPath): ligand/receptor genes, mode.
3. Immune Dictionary (Cui et al., Nature 2024): cell-type-specific in vivo cytokine responses.
4. NicheNet ligand–target prior, PROGENy / MSigDB Hallmarks: weighted response genes.
5. Literature curation (`data/priors/curated/*.tsv`): sender cell types, brain-specific and
   tumor-microenvironment interactions; every row has a PMID.

The licenses of redistributed tables need checking (e.g. CellChatDB is GPL-3). Where needed,
we ship build scripts instead of the tables themselves.

## GO source (implemented: `priors/sources/go.py`, `scripts/build_go_priors.py`)

- Gene-set rule, reverse-engineered from CausalInteractionBench: non-NOT MGI annotations, any
  evidence code, propagated to `is_a` descendants of the signal's production (response) GO terms.
  On the 2025-07-22 GO release this reproduces the published pairs with a mean Jaccard of 0.94
  (0.88 on the 2026 release, because of annotation drift).
- Merged GO IDs (`alt_id`) and obsolete IDs with a `replaced_by` are remapped to the current term;
  the remaining unresolved IDs are listed in `build_report.tsv`.
- Genes in both the production and the response set are removed from both (`--overlap_policy`).
- Signals need non-empty production and response sets (CIB's rule): 131/234 are kept.
- Cell types are `ANY_CELL`, `evidence_type=go_annotation`, the sender role is `production`.
- Caveat: GO production sets are mostly regulators and often lack the ligand itself (Ifng is not
  in "type II interferon production"), so ligand–receptor DB sources are needed for sender ligands.

## Agentic literature curation (implemented: `priors/agents/`, `scripts/curate_priors.py`)

Fills what databases lack (sender/receiver cell types, tissue context, literature evidence).
Fully automatic after a one-time pilot; no human accepts or rejects rows.

1. **Curator agent** (per signal; OpenAI Responses API with tools, up to 25 turns, the last one
   forced to submit): searches PubMed, reads abstracts and open-access full text (PMC BioC), maps cell types to Cell Ontology, resolves MGI symbols, submits entries with
   verbatim evidence quotes.
2. **Deterministic checks**: PMIDs exist, quotes occur verbatim in the abstract or open-access full text, valid
   non-obsolete CL IDs (no wildcard), valid UBERON pattern, genes resolved via MGI
   (unknown genes dropped), no sender/receiver gene overlap. Any hard failure rejects.
3. **Two independent verifiers** (`verifier_strict`, `verifier_skeptic`) judge the claim from the
   cited abstracts only; both must return "supported".
4. **Fixed rules**: database rows win conflicts; entries for the same claim are merged by an
   evidence-weighted vote on effect sign (losing side dropped, tie -> unknown sign at minimum
   confidence; genes with contradictory directions dropped); confidence = 0.4 / 0.6 / 0.7 for 1 / 2 / 3+
   verified PMIDs, +0.2 with database support, capped at 0.9 (`configs/priors/agent_config.json`).
5. **Reproducibility**: every LLM and PubMed call is stored in a content-addressed ledger;
   `--replay` rebuilds a run offline, byte for byte, without an API key. Prompts are versioned
   files; the prompt hash is recorded in each row's `sources`.
6. **Budget**: hard USD cap per run (default $100), enforced from token usage and configured prices.
7. **Quality gate**: the pilot (`--mode pilot`) writes `review_sheet.tsv`; its human labels are
   the gold set. Later runs with `--gold` report precision/recall and fail below
   `gold_min_precision`.

## Leakage control

- **Umbrella signals.** A signal whose GO terms are `is_a` ancestors of at least 2 other signals'
  terms ("cytokine", "lipid", "hormone", ...) is an umbrella. It gets its own family
  `umbrella_<name>` instead of chaining unrelated signals into one family.
- **`broader_signals`.** Each row lists the signals that subsume it. `PriorTable.family_split()`
  removes from training both the umbrellas above a held-out signal and the signals below a
  held-out umbrella.
- **Families.** Non-umbrella signals are linked when production and response gene sets are both
  ≥ 0.5 nested (overlap coefficient). Curated overrides
  (`priors/resources/go_family_overrides.tsv`) cover shared-receptor groups: IFN-α/β and
  IL-2/4/13/15.

- v0: hold out whole `signal_family` groups for evaluation; train-time priors exclude them.
- Later: a source-based split (DB/literature for training, GO for evaluation) and negative
  controls (shuffled sender→receiver pairs, reversed direction).

## Code layout (planned)

```
src/spatial_gnn/priors/
  schema.py      ontology.py    genes.py    build.py    adapter.py
  sources/{go,cellchat,omnipath,immune_dictionary,nichenet,curated}.py
data/priors/curated/      # hand-curated rows (tracked)
data/priors/releases/vX/  # built tables + manifest
```

## Open items
- Prior-fitting mechanism (Layer C): intervention-consistency loss vs gradient-sign
  regularizer vs architectural gating. To be decided after the v0 table exists.
- Context-adaptive layer: learned per-(interaction, context) weight, initialized from
  `confidence` and shrunk toward the global value.
