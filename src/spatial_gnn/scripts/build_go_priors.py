"""
Build the GO-derived part of the causal prior table.

Example:
    python src/spatial_gnn/scripts/build_go_priors.py \
        --obo /path/go-basic.obo --gaf /path/mgi.gaf.gz \
        --term_table /path/CausalInteractionBench/go_ids_dataframe.csv \
        --out_dir /path/priors_releases/go_v0 \
        --reference_pairs /path/CausalInteractionBench/pairs

Writes interactions.tsv, signatures.tsv, prior_table_wide.tsv, SCHEMA_VERSION,
build_report.tsv (one row per input signal) and, with --reference_pairs,
reference_comparison.tsv.
"""
import argparse
import json
import os

from spatial_gnn.priors.sources.go import (
    DEFAULT_FAMILY_OVERRIDES,
    GOAnnotator,
    build_go_prior_table,
    compare_with_reference_pairs,
    load_family_overrides,
    load_gaf,
    load_go_ontology,
    read_term_table,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--obo", required=True, help="go-basic.obo")
    parser.add_argument("--gaf", required=True, help="mgi.gaf(.gz)")
    parser.add_argument("--term_table", required=True, help="CausalInteractionBench-style go_ids_dataframe.csv")
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--overlap_policy", default="drop_both", choices=["drop_both", "keep_in_production", "keep_in_response"])
    parser.add_argument("--min_production_genes", type=int, default=1)
    parser.add_argument("--min_response_genes", type=int, default=1)
    parser.add_argument("--max_genes", type=int, default=None, help="drop signals with a larger production or response set")
    parser.add_argument("--family_threshold", type=float, default=0.5)
    parser.add_argument("--family_overrides", default=DEFAULT_FAMILY_OVERRIDES, help="TSV of signal_name -> signal_family ('none' to disable)")
    parser.add_argument("--confidence", type=float, default=0.5)
    parser.add_argument("--reference_pairs", default=None, help="CausalInteractionBench pairs/ directory to compare against")
    args = parser.parse_args()

    terms, go_version = load_go_ontology(args.obo)
    annotations, gaf_date = load_gaf(args.gaf)
    term_table = read_term_table(args.term_table)
    overrides = None if args.family_overrides == "none" else load_family_overrides(args.family_overrides)
    print(f"GO {go_version} | MGI GAF {gaf_date} | {len(term_table)} signals in term table", flush=True)

    table, report = build_go_prior_table(
        term_table, terms, annotations,
        go_version=go_version, gaf_date=gaf_date,
        overlap_policy=args.overlap_policy,
        min_production_genes=args.min_production_genes,
        min_response_genes=args.min_response_genes,
        max_genes=args.max_genes,
        family_threshold=args.family_threshold,
        family_overrides=overrides,
        confidence=args.confidence,
    )
    validation = table.validate()
    print(validation, flush=True)
    table.write(args.out_dir)
    report.to_csv(os.path.join(args.out_dir, "build_report.tsv"), sep="\t", index=False)

    summary = {
        "go_version": go_version,
        "gaf_date": gaf_date,
        "n_input_signals": len(term_table),
        "n_interactions": len(table),
        "n_families": int(table.interactions["signal_family"].nunique()),
        "n_umbrella_signals": int(report["is_umbrella"].sum()),
        "dropped": report.loc[~report["kept"], "drop_reason"].value_counts().to_dict(),
        "n_signals_with_shared_genes_removed": int((report["n_shared_removed"] > 0).sum()),
        "n_validation_warnings": len(validation.warnings),
        "args": vars(args),
    }

    if args.reference_pairs:
        cmp = compare_with_reference_pairs(term_table, GOAnnotator(terms, annotations), args.reference_pairs)
        cmp.to_csv(os.path.join(args.out_dir, "reference_comparison.tsv"), sep="\t", index=False)
        summary["reference_mean_jaccard"] = round(float(cmp["jaccard"].mean()), 4)
        summary["reference_exact_matches"] = f"{int((cmp['jaccard'] == 1).sum())}/{len(cmp)}"
        print(f"vs reference pairs: mean Jaccard {summary['reference_mean_jaccard']}, exact {summary['reference_exact_matches']}")

    with open(os.path.join(args.out_dir, "build_summary.json"), "w") as f:
        json.dump(summary, f, indent=2, default=str)
    print(json.dumps({k: v for k, v in summary.items() if k != "args"}, indent=2, default=str))


if __name__ == "__main__":
    main()
