"""Execução individual; não inicia campanhas nem usa checkpoints antigos."""
import argparse
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import scipy
from hybrid_p1 import HybridP1, Parameters
from problem_data import smooth_problem, ramp_problem
from measure import errors


def relative_primal(new, old):
    numerator = float(np.max(np.abs(new-old)))
    denominator = float(np.max(np.abs(new)))
    return numerator/denominator if denominator else (0. if numerator == 0 else float('inf'))


def relative_coefficient(new, old):
    denominator = float(np.linalg.norm(new))
    numerator = float(np.linalg.norm(new-old))
    return numerator/denominator if denominator else (0. if numerator == 0 else float('inf'))


def iterate(model, out):
    """Relaxação do coeficiente desde a primeira atualização, como nos dados anteriores."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    p = model.par
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()
              for path in Path(__file__).parent.glob('*.py')}
    protocol = dict(parameters=asdict(p), problem=model.problem.name,
                    epsilon=model.problem.epsilon, velocity=list(model.problem.b),
                    reaction=model.problem.c, mu='sqrt(area), sem fator de saída',
                    zeta='xi', initial_xi='0.5 sqrt(area) norm(b)',
                    primal_boundary='restrição dos testes e incógnitas antes da condensação; sem overwrite',
                    boundary_vertices='todas as incidências locais, inclusive contato só no vértice',
                    coefficient_argument='primal recuperado do sistema restrito',
                    source_and_residual_quadrature=model.quadrature_name,
                    stop='variação relativa máxima nodal do primal < tolerância OU máximo de atualizações',
                    initial_solve_index=0, other_indicators='somente diagnósticos',
                    physical_coefficients='constantes; rho=c',
                    elements=model.n_elem, vertices=len(model.points), h_max=model.h_max,
                    mesh_sha256=hashlib.sha256(model.points.tobytes()+model.triangles.tobytes()).hexdigest(),
                    C_E_max=float(model.C_E.max()),
                    coercivity_alpha=float(1-np.sqrt(model.C_E.max()/p.sigma)),
                    numpy_version=np.__version__, scipy_version=scipy.__version__, source_sha256=hashes)
    (out/'protocol.json').write_text(json.dumps(protocol, indent=2, ensure_ascii=False))
    # A inicialização independe de C_mu para coincidir com os experimentos anteriores.
    xi = .5*np.sqrt(model.areas)*np.linalg.norm(model.problem.b)
    U, trace, diagnostics = model.solve(xi)
    raw = model.coefficient(U[:, :3])
    history = []
    trajectory = [xi.copy()]

    def save(path):
        np.savez_compressed(path, points=model.points, triangles=model.triangles,
                            uh=U[:, :3], ub=U[:, 3], trace=trace, xi=xi,
                            raw_xi=raw, fixed_primal=model.fixed[:, :3],
                            prescribed_primal=model.prescribed[:, :3], C_E=model.C_E)

    save(out/'initial.npz')
    with (out/'history.csv').open('w', newline='') as f:
        writer = None
        for k in range(1, p.max_updates+1):
            next_xi = (1-p.relaxation)*xi+p.relaxation*raw
            next_U, next_trace, diagnostics = model.solve(next_xi)
            next_raw = model.coefficient(next_U[:, :3])
            ru = relative_primal(next_U[:, :3], U[:, :3])
            rxi = relative_coefficient(next_xi, xi)
            rfp = relative_coefficient(next_xi, next_raw)
            U, trace, xi, raw = next_U, next_trace, next_xi, next_raw
            trajectory.append(xi.copy())
            nonlinear = model.residuals(U, trace, raw)
            row = dict(update=k, r_u=ru, r_xi=rxi, r_fp=rfp,
                       xi_min=float(xi.min()), xi_max=float(xi.max()),
                       uh_min=float(U[:, :3].min()), uh_max=float(U[:, :3].max()),
                       **diagnostics, nonlinear_weak_residual=nonlinear['linear_relative'])
            if writer is None:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            f.flush()
            history.append(row)
            if k % 100 == 0 or ru < p.tolerance_primal or k == p.max_updates:
                save(out/f'step{k:04d}.npz')
                print(json.dumps(row, allow_nan=True), flush=True)
            if ru < p.tolerance_primal:
                break
    save(out/'solution.npz')
    np.savez_compressed(out/'xi_history.npz', xi=np.asarray(trajectory))
    result = dict(**protocol, **history[-1], updates=k, auxiliary_solves=k+1,
                  primal_tolerance_reached=ru < p.tolerance_primal,
                  termination_reason='primal_tolerance' if ru < p.tolerance_primal else 'iteration_limit',
                  nonlinear_equation_certified=False,
                  nonlinear_note='A parada só no primal não certifica a equação não linear; ver diagnósticos.',
                  errors=errors(model, U, trace) if model.problem.name == 'smooth' else None, elapsed_seconds=time.perf_counter()-start)
    (out/'summary.json').write_text(json.dumps(result, indent=2, ensure_ascii=False))
    (out/'DONE').touch()
    return result


def main():
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument('--problem', choices=['smooth', 'ramp'], required=True)
    a.add_argument('--n', type=int, required=True)
    a.add_argument('--mesh', type=Path, help='NPZ com points e triangles; usa a geometria sem gerar outra malha.')
    a.add_argument('--C-mu', type=float, required=True)
    a.add_argument('--out', type=Path, required=True)
    args = a.parse_args()
    problem = smooth_problem(1e-4) if args.problem == 'smooth' else ramp_problem(1e-8)
    mesh = None
    if args.mesh is not None:
        with np.load(args.mesh) as data:
            mesh = data['points'], data['triangles']
    m = HybridP1(args.n, problem, Parameters(C_mu=args.C_mu), mesh=mesh)
    result = iterate(m, args.out)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
