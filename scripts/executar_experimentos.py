#!/usr/bin/env python3
"""Run the ten paper cases using the unchanged numerical core."""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path

import numpy as np

from experimentos import (ROOT, build_model, check_numerical_integrity,
                         completed_case_is_compatible, configuration,
                         metadata, selected_cases, write_json)
from run import iterate
from error_general import errors as layer_errors


def execute(case, batch):
    folder = batch / case['id']
    model = build_model(case)
    print(f"START {case['id']}", flush=True)
    result = iterate(model, folder)
    if case['problem'] == 'sine':
        with np.load(folder / 'solution.npz', allow_pickle=False) as saved:
            U = np.column_stack((saved['uh'], saved['ub']))
            trace = saved['trace'].copy()
        e12 = layer_errors(model, U, trace, 12)
        e16 = layer_errors(model, U, trace, 16)
        differences = {key: abs(e16[key] - e12[key]) / max(abs(e16[key]), 1e-30)
                       for key in ('L2', 'H1_broken', 'energy_physical')}
        result.update(errors=e16, errors_order12=e12,
                      error_quadrature_relative_difference_12_16=differences)
        write_json(folder / 'errors_postprocess.json', dict(
            errors_order12=e12, errors_order16=e16, relative_difference_12_16=differences))
        (folder / 'POSTPROCESS_DONE').touch()

    # The unchanged run.py contains a fixed historical description of mu.
    # Correct only that output description, never the calculation.
    protocol = json.loads((folder / 'protocol.json').read_text())
    protocol.update(metadata(case))
    result.update(metadata(case))
    write_json(folder / 'protocol.json', protocol)
    write_json(folder / 'summary.json', result)
    (folder / 'ARTICLE_DONE').touch()
    print('FINISH ' + json.dumps(dict(case=case['id'], updates=result['updates'],
          r_u=result['r_u'], termination_reason=result['termination_reason'],
          errors=result['errors']), ensure_ascii=False), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true', help='List the cases without solving the PDE.')
    parser.add_argument('--case', default='all', help='An identifier from --list, or all.')
    parser.add_argument('--out', type=Path,
                        help='Output root; each case receives its own subdirectory.')
    parser.add_argument('--resume', action='store_true',
                        help='Reuse compatible complete cases; do not continue incomplete checkpoints.')
    args = parser.parse_args()
    check_numerical_integrity()
    cases = selected_cases(args.case)
    if args.list:
        for case in cases:
            print(f"{case['id']}: n={case['n']}, mu_factor={case['mu_factor']}")
        return
    batch = (args.out if args.out is not None else
             ROOT / 'resultados' / datetime.now().strftime('execucao_%Y%m%d_%H%M%S')).resolve()
    reference = (ROOT / 'dados').resolve()
    if batch == reference or reference in batch.parents:
        parser.error('New runs must be stored outside dados/, which contains the preserved references.')
    # Check every destination before starting any case.
    for case in cases:
        folder = batch / case['id']
        if folder.exists() and not (args.resume and completed_case_is_compatible(case, folder)):
            parser.error(f'Existing or incomplete destination: {folder}. Choose another output directory.')
    batch.mkdir(parents=True, exist_ok=True)
    inputs = batch / 'configuracoes'
    inputs.mkdir(exist_ok=True)
    for case in cases:
        folder = batch / case['id']
        if folder.exists():
            print(f"REUSE {case['id']}", flush=True)
            continue
        write_json(inputs / f"{case['id']}.json", dict(
            case=case, parameters=configuration()['parameters'],
            initial_xi=configuration()['initial_xi'], numerical_source_sha256=check_numerical_integrity()))
        execute(case, batch)
    print(f'Results directory: {batch}', flush=True)


if __name__ == '__main__':
    main()
