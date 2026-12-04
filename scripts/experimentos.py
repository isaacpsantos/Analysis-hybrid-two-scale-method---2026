"""External experiment configuration; the numerical core in codigo/ is unchanged."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'codigo'))

from benchmarks import problem_for
from hybrid_p1 import HybridP1, Parameters


def configuration():
    return json.loads((ROOT / 'configuracoes' / 'artigo.json').read_text(encoding='utf-8'))


def selected_cases(selection='all'):
    cases = configuration()['cases']
    if selection == 'all':
        return cases
    matches = [case for case in cases if case['id'] == selection]
    if not matches:
        raise ValueError(f'Unknown case: {selection}')
    return matches


def numerical_hashes():
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((ROOT / 'codigo').glob('*.py'))}


def check_numerical_integrity():
    expected = json.loads((ROOT / 'reproducibilidade' / 'codigo_numerico_sha256.json').read_text())
    actual = numerical_hashes()
    if actual != expected:
        changed = sorted(name for name in set(actual) | set(expected)
                         if actual.get(name) != expected.get(name))
        raise ValueError(f'The numerical core differs from the preserved version: {changed}')
    return actual


def mesh_digest(points, triangles):
    return hashlib.sha256(points.tobytes() + triangles.tobytes()).hexdigest()


def build_model(case):
    """Use the final paper settings and frozen mesh without reconstructing connectivity."""
    with np.load(ROOT / case['mesh'], allow_pickle=False) as saved:
        points, triangles = saved['points'].copy(), saved['triangles'].copy()
    if mesh_digest(points, triangles) != case['mesh_sha256']:
        raise ValueError(f"The saved mesh has changed: {case['id']}")
    parameters = Parameters(**configuration()['parameters'])
    problem = problem_for(case['problem'])
    model = HybridP1(case['n'], problem, parameters, mesh=(points, triangles))
    # This scale enters only the coefficient law. Core matrix assembly does
    # not depend on mu; the initialization of xi in run.iterate is preserved.
    model.mu = case['mu_factor'] * np.sqrt(model.areas)
    if mesh_digest(model.points, model.triangles) != case['mesh_sha256']:
        raise ValueError(f"Model construction changed the mesh: {case['id']}")
    return model


def metadata(case):
    factor = case['mu_factor']
    return dict(
        mu=('sqrt(area), on every element' if factor == 1.
            else '1.5 sqrt(area), on every element'),
        mu_factor=factor,
        article_case=case['id'],
        launch_configuration='configuracoes/artigo.json',
    )


def write_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def completed_case_is_compatible(case, folder):
    """--resume reuses only complete runs with this configuration."""
    folder = Path(folder)
    required = ('ARTICLE_DONE', 'summary.json', 'protocol.json', 'solution.npz', 'history.csv')
    if not all((folder / name).is_file() for name in required):
        return False
    summary = json.loads((folder / 'summary.json').read_text())
    return (summary['parameters'] == configuration()['parameters']
            and summary['mesh_sha256'] == case['mesh_sha256']
            and summary.get('mu_factor') == case['mu_factor']
            and summary['source_sha256'] == numerical_hashes()
            and isinstance(summary.get('errors'), dict))
