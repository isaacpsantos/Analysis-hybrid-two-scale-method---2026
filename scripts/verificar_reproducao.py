#!/usr/bin/env python3
"""Check sources, meshes, saved fields and results without solving the PDE again."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from experimentos import (ROOT, build_model, check_numerical_integrity,
                         configuration, mesh_digest, selected_cases, write_json)
from measure import errors as smooth_errors
from error_general import errors as layer_errors

ERROR_KEYS = ('L2', 'H1_broken', 'energy_physical')


def check_case(case, folder, recompute_errors=False):
    model = build_model(case)
    summary = json.loads((folder / 'summary.json').read_text())
    expected = json.loads((ROOT / 'dados/referencias' / case['id'] / 'summary.json').read_text())
    with np.load(folder / 'solution.npz', allow_pickle=False) as saved:
        fields = {key: saved[key].copy() for key in saved.files}
    assert mesh_digest(fields['points'], fields['triangles']) == case['mesh_sha256']
    assert summary['mesh_sha256'] == case['mesh_sha256']
    params = summary['parameters']
    for key in ('sigma', 'tau_R', 'quadrature_order', 'edge_quadrature_order',
                'relaxation', 'tolerance_primal'):
        assert params[key] == configuration()['parameters'][key], (case['id'], key)
    factor = summary.get('mu_factor', 1.)
    assert params['C_mu'] * factor == .5 * case['mu_factor']
    assert params['max_updates'] in (100, 2000), 'The cap differs from the final or historical protocol.'
    assert summary['updates'] <= 100 and summary['primal_tolerance_reached']
    assert summary['termination_reason'] == 'primal_tolerance'
    assert summary['auxiliary_solves'] == summary['updates'] + 1
    assert summary['r_u'] < configuration()['parameters']['tolerance_primal']
    with (folder / 'history.csv').open(newline='') as stream:
        history = list(csv.DictReader(stream))
    assert len(history) == summary['updates']
    assert int(history[-1]['update']) == summary['updates']
    assert float(history[-1]['r_u']) == summary['r_u']
    U = np.column_stack((fields['uh'], fields['ub']))
    raw = model.coefficient(fields['uh'])
    np.testing.assert_allclose(raw, fields['raw_xi'], rtol=1e-12, atol=1e-14)
    frozen = model.residuals(U, fields['trace'], fields['xi'])
    recalculated = model.residuals(U, fields['trace'], raw)
    assert frozen['linear_relative'] < 1e-8
    assert frozen['primal_constraint_max'] == 0.
    assert frozen['trace_constraint_max'] == 0.
    with np.load(folder / 'initial.npz', allow_pickle=False) as initial:
        xi0 = .5 * np.sqrt(model.areas) * np.linalg.norm(model.problem.b)
        np.testing.assert_array_equal(initial['xi'], xi0)

    # Compare at the published precision and record the unrounded differences.
    differences = {}
    for key in ERROR_KEYS:
        new, ref = summary['errors'][key], expected['errors'][key]
        assert f'{new:.3e}' == f'{ref:.3e}', (case['id'], key, new, ref)
        differences[key] = abs(new - ref)
    assert summary['updates'] == expected['updates'], (case['id'], 'N_it')

    recomputed = None
    if recompute_errors:
        if case['problem'] == 'smooth':
            recomputed = smooth_errors(model, U, fields['trace'], 16)
        else:
            e12 = layer_errors(model, U, fields['trace'], 12)
            recomputed = layer_errors(model, U, fields['trace'], 16)
            for key in ERROR_KEYS:
                np.testing.assert_allclose(e12[key], recomputed[key], rtol=1e-10, atol=1e-12)
        for key in ERROR_KEYS:
            np.testing.assert_allclose(recomputed[key], summary['errors'][key], rtol=1e-10, atol=1e-12)
    return dict(
        case=case['id'], verified=True, updates=summary['updates'],
        h_max=summary['h_max'], raw_coefficient_max_difference=float(np.max(abs(raw-fields['raw_xi']))),
        frozen_residual=frozen, recalculated_residual=recalculated,
        error_absolute_differences=differences, recomputed_errors=recomputed,
        historical_cap= params['max_updates'] == 2000,
        effective_C_mu_mu_factor=params['C_mu'] * factor,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=ROOT / 'dados/referencias')
    parser.add_argument('--out', type=Path, default=ROOT / 'saidas/verificacao')
    parser.add_argument('--case', default='all', help='One case identifier, or all.')
    parser.add_argument('--recompute-errors', action='store_true',
                        help='Reevaluate error norms on the saved fields without a new PDE solve.')
    args = parser.parse_args()
    hashes = check_numerical_integrity()
    results = []
    for case in selected_cases(args.case):
        print(f"VERIFY {case['id']}", flush=True)
        results.append(check_case(case, args.data_dir / case['id'], args.recompute_errors))
    args.out.mkdir(parents=True, exist_ok=True)
    report = dict(all_verified=True, cases=results, numerical_source_sha256=hashes,
                  new_pde_solves=0, comparison='errors rounded to four significant digits; exact iteration counts',
                  coefficient_check_rtol=1e-12, coefficient_check_atol=1e-14)
    write_json(args.out / 'verificacao.json', report)
    print(f'{len(results)} cases checked; no new PDE solve. Report: {args.out.resolve()}')


if __name__ == '__main__':
    main()
