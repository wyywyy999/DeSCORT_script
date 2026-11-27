#!/usr/bin/env python3
"""Compare cross-modality profiles and run the built-in temporal retrieval workflow.

Configure all paths and run options in 06_compare.sh (A549, 150 epochs;
output: result/06_compare/A549_150epochs). Run 05_umap.sh first to prepare the
model/original profile bundles under result/05_umap/A549_150epochs. The pooled-profile and
time-stratified retrieval analyses intentionally retain separate definitions.
Distance, MRR and Hit figures use individual noncontrol compound-target pairs without
within-gene averaging; CRISPR-ORF contributes one observation per gene.
Profile comparison also plots Model–Original Top-k ranking overlap for
individual Compound–CRISPR/Compound–ORF pairs and unique CRISPR–ORF pairs
(k=5,10,...,100 by default). Output root is configured in 06_compare.sh.
Temporal A/B candidates include SMILES and InChIKey from the compound metadata
configured in 06_compare.sh, joined by exact Broad Sample ID rather than name.
Candidate exports use predicted_gene and place SMILES and InChIKey last.
Candidates must pass the configured rank thresholds in at least 3/4 time
comparisons per modality/compound ID/gene by default. A/B per-modality mean
tables are exported automatically using the shared candidate-filtering code.
Full runs export 11 sequentially numbered figures: eight pooled-profile views
and three temporal retrieval views. Scatter, four-panel Hit and individual
Hit@K figures are omitted; their numerical statistics remain available.
"""

# Support direct execution from this checkout, independently of the working directory.
from pathlib import Path as _Path
import sys as _sys
_SOURCE = _Path(__file__).resolve().parents[2] / 'src'
if str(_SOURCE) not in _sys.path:
    _sys.path.insert(0, str(_SOURCE))

from pathlib import Path
import json
import csv
from threadpoolctl import threadpool_limits

from descort.multimodality.comparison import (
    MODALITIES,
    CONTROL_NAMES,
    CRISPR_GUIDE,
    PROFILE_KEYS,
    _read_wells,
    load_model_profiles,
    pair_identities,
    sha256_file_set,
    run_comparison,
    load_profile_bundle,
    plot_profile_hits,
    audit_pdf,
    run_temporal,
    parse_args,
    validate_comparison,
    write_combined_report,
)


from descort.multimodality.output import clean_analysis_outputs, compact_json, set_output_root


@clean_analysis_outputs
def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    set_output_root(args.output_dir)
    for name in ['audit_panel_alignment.py', 'audit_pdf_text.py', 'audit_figure_collisions.py']:
        if not (args.qa_tools_dir / name).is_file():
            raise FileNotFoundError(args.qa_tools_dir / name)
    manifest = {'status': 'running', 'stages': {}, 'parameters': {
        name: str(value) if isinstance(value, Path) else value for name, value in vars(args).items()}}
    compact_json(args.output_dir / 'run_parameters.json', manifest['parameters'])
    manifest_path = args.output_dir / 'run_status.csv'
    def save_status():
        row = {'status': manifest['status'], **manifest['stages'],
               'cell_line': args.cell_line, 'model_epochs': args.model_epochs,
               'error': manifest.get('error', '')}
        with manifest_path.open('w', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
    save_status()
    try:
        if 'comparison' in args.stages:
            validate_comparison(args)
            if not args.dry_run:
                with threadpool_limits(limits=args.threads):
                    run_comparison(args)
            manifest['stages']['comparison'] = 'validated' if args.dry_run else 'complete'
            save_status()
        if 'temporal' in args.stages:
            run_temporal(args)
            manifest['stages']['temporal'] = 'validated' if args.dry_run else 'complete'
            save_status()
        if not args.dry_run:
            write_combined_report(args)
        manifest['status'] = 'validated' if args.dry_run else 'complete'
        save_status()
        print(f'Finished ({manifest["status"]}): {args.output_dir}', flush=True)
    except Exception as error:
        manifest.update(status='failed', error=f'{type(error).__name__}: {error}')
        save_status()
        raise



if __name__ == "__main__":
    main()
