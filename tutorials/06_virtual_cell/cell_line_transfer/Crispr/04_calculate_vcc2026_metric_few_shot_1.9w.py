#!/usr/bin/env python3
"""Calculate DeSCORT and PM metrics for the six few-shot 1.9w exports."""

# Support both an installed package and direct execution from this checkout.
from pathlib import Path as _Path
import sys as _sys
_SOURCE = _Path(__file__).resolve().parents[4] / "src"
if str(_SOURCE) not in _sys.path:
    _sys.path.insert(0, str(_SOURCE))

import json
import os
from pathlib import Path
import sys
import warnings
import argparse

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(key, '4')

HERE = Path(__file__).resolve().parent

import numpy as np
import pandas as pd
from descort.vc.fast_cp_metrics import evaluate_files, validate_mwu

from descort.vc.metric_cli import (
    inspect_crispr_input as inspect_input,
    boolean,
)


def check_inputs(args):
    inputs = {'truth': (args.ground_truth_path, args.ground_truth_layer),
              'prediction': (args.prediction_path, args.prediction_layer)}
    if args.baseline_path is not None:
        inputs['baseline'] = (args.baseline_path, args.baseline_layer)
    checked = {name: inspect_input(path, layer, args.pert_col, args.control_name)
               for name, (path, layer) in inputs.items()}
    reference = checked['truth']
    for name, current in checked.items():
        if not reference[3].equals(current[3]):
            raise ValueError(f'{name}: feature names/order differ from ground truth; no automatic reordering or column removal')
        if reference[4] is not None and current[4] is not None and not np.array_equal(reference[4], current[4]):
            raise ValueError(f'{name}: feature IDs differ from ground truth')
        if set(reference[2]) != set(current[2]):
            raise ValueError(f'{name}: perturbation set differs from ground truth')
        if args.strict_alignment and (not reference[1].equals(current[1]) or not np.array_equal(reference[2], current[2])):
            raise ValueError(f'{name}: sample IDs/order/labels differ from ground truth')
    provenance = {name: entry[0] for name, entry in checked.items()}
    print(pd.DataFrame(provenance).T.to_string(), flush=True)
    if any(info['in_sample'] is True for info in provenance.values()):
        warnings.warn('Input has in_sample=True; check the actual model training/test split before interpreting perturbation-prediction performance.')
    return provenance


def main():
    """Evaluate the six exported few-shot datasets for DeSCORT and PM."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data_dir', '--data-dir', type=Path, required=True)
    parser.add_argument('--result_root', '--result-root', type=Path, required=True)
    parser.add_argument('--shots', nargs='+', type=int, default=[0, 10, 50, 100, 500, 1000])
    parser.add_argument('--cache_dir', type=Path)
    parser.add_argument('--pert_col', default='Perturb_Gene')
    parser.add_argument('--control_name', default='nontargeting')
    for name in ('ground_truth_layer', 'prediction_layer', 'baseline_layer'):
        parser.add_argument('--'+name)
    for name, default in [('dedup_controls', True), ('strict_alignment', True),
                          ('copy_truth_controls', False), ('reuse_cache', True), ('show_progress', True)]:
        parser.add_argument('--'+name, type=boolean, default=default)
    parser.add_argument('--fdr_scope', choices=['per_pert', 'global'], default='per_pert')
    parser.add_argument('--n_jobs', type=int, default=8)
    parser.add_argument('--blas_threads', type=int, default=4)
    parser.add_argument('--scipy_checks', type=int, default=100)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    if min(args.n_jobs, args.blas_threads, args.scipy_checks) < 1 or any(s < 0 for s in args.shots):
        parser.error('Worker/check counts must be positive and shots nonnegative')
    if args.copy_truth_controls and not args.strict_alignment:
        parser.error('copy_truth_controls requires strict_alignment=true')
    args.shots = list(dict.fromkeys(args.shots))
    args.data_dir = args.data_dir.expanduser().resolve()
    args.result_root = args.result_root.expanduser().resolve()
    plans = []
    # Resolve every requested file before starting a potentially long evaluation.
    for shot in args.shots:
        folder = args.data_dir/f'shot_{shot}'
        predictions = sorted(folder.glob('*_pred_data.h5ad'))
        if len(predictions) != 1:
            raise ValueError(f'{folder}: expected exactly one *_pred_data.h5ad, found {predictions}')
        truth, baseline = folder/'ground_truth.h5ad', folder/'perturb_mean_data.h5ad'
        for path in (truth, baseline):
            if not path.is_file():
                raise FileNotFoundError(path)
        plans.append((shot, truth, predictions[0], baseline))
    validation = validate_mwu()
    print('Synthetic MWU validation:', validation, flush=True)
    provenance_rows = []
    for shot, truth, prediction, baseline in plans:
        current = argparse.Namespace(**vars(args), ground_truth_path=truth,
                                     prediction_path=prediction, baseline_path=baseline)
        provenance = check_inputs(current)
        provenance_rows.extend(dict(shot=shot, model={'truth':'GroundTruth', 'prediction':'DeSCORT',
                                                     'baseline':'PM'}[name], **info)
                               for name, info in provenance.items())
    args.result_root.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(provenance_rows).to_csv(args.result_root/'DeSCORT_PM_input_checks.csv', index=False)
    if args.check_only:
        print('All requested shot inputs passed metadata/alignment checks; metrics were not calculated.', flush=True)
        return
    for shot, truth, prediction, baseline in plans:
        cache = args.cache_dir/f'shot_{shot}' if args.cache_dir else args.result_root/'DeSCORT'/f'shot_{shot}'/'de_cache'
        common = dict(cache_dir=cache, pert_col=args.pert_col, control=args.control_name,
                      ground_truth_layer=args.ground_truth_layer, dedup_controls=args.dedup_controls,
                      strict_alignment=args.strict_alignment, copy_truth_controls=args.copy_truth_controls,
                      n_jobs=args.n_jobs, blas_threads=args.blas_threads, scipy_checks=args.scipy_checks,
                      fdr_scope=args.fdr_scope, reuse_cache=args.reuse_cache, show_progress=args.show_progress)
        pair = {}
        for label, path, layer in [('DeSCORT', prediction, args.prediction_layer),
                                   ('PM', baseline, args.baseline_layer)]:
            outdir = args.result_root/label/f'shot_{shot}'
            outdir.mkdir(parents=True, exist_ok=True)
            (outdir/'cli_parameters.json').write_text(json.dumps(
                {**vars(args), 'shot':shot, 'model':label, 'ground_truth_path':truth,
                 'prediction_path':path, 'prediction_layer':layer}, default=str, indent=2)+'\n')
            print(f'Calculating {label}: shot_{shot}', flush=True)
            result = evaluate_files(path, truth, outdir, prediction_layer=layer,
                                    result_name='model', **common)
            pair[label] = result['raw']
            print(result['raw'].to_frame(label).to_string(), flush=True)
        pd.DataFrame(pair).to_csv(args.result_root/'DeSCORT'/f'shot_{shot}'/'DeSCORT_vs_PM.csv')
        # Rebuild only this experiment's table; existing other-model tables remain available.
        rows = []
        for label in ('DeSCORT', 'PM'):
            for folder in sorted((args.result_root/label).glob('shot_*')):
                path = folder/'model_metrics.csv'
                if path.is_file():
                    raw = pd.read_csv(path, index_col=0).iloc[:, 0]
                    rows.append(dict(model=label, shot=int(folder.name.split('_')[1]), **raw.to_dict()))
        table = pd.DataFrame(rows).sort_values(['model', 'shot'])
        table.to_csv(args.result_root/'DeSCORT_PM_comparison.csv', index=False)
        table.to_excel(args.result_root/'DeSCORT_PM_comparison.xlsx', index=False)
    print('Results:', args.result_root, flush=True)


if __name__ == '__main__':
    main()
