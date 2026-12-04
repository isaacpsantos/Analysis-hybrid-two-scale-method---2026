"""Verificações de implementação, não uma campanha de experimentos."""
import json
from pathlib import Path
import tempfile
import numpy as np
from hybrid_p1 import HybridP1, Parameters, EDGES, shapes
from problem_data import Problem, smooth_problem, triangle_rule
from measure import errors


def complete_system(model, xi):
    """Monta todas as incógnitas locais e de traço, sem condensação."""
    size = 4*model.n_elem+len(model.points)
    A, F = np.zeros((size, size)), np.zeros(size)
    for k, local in enumerate(model.matrices(xi)):
        ids = np.r_[4*k+np.arange(4), 4*model.n_elem+model.triangles[k]]
        A[np.ix_(ids, ids)] += local
        F[ids] += model.load[k]
    fixed = np.r_[model.fixed.ravel(), model.boundary]
    prescribed = np.r_[model.prescribed.ravel(), np.where(model.boundary, model.g, 0.)]
    free = np.flatnonzero(~fixed)
    prescribed[free] = np.linalg.solve(A[np.ix_(free, free)], (F-A @ prescribed)[free])
    return prescribed[:4*model.n_elem].reshape(-1, 4), prescribed[4*model.n_elem:]


def direct_local_form(model, k, xi):
    """Integra cada par de funções diretamente da fórmula variacional."""
    p, par = model.problem, model.par
    vertices = model.points[model.triangles[k]]
    x, y = vertices[:, 0], vertices[:, 1]
    area = ((x[1]-x[0])*(y[2]-y[0])-(x[2]-x[0])*(y[1]-y[0]))/2
    grad = np.array([[y[1]-y[2], x[2]-x[1]],
                     [y[2]-y[0], x[0]-x[2]],
                     [y[0]-y[1], x[1]-x[0]]])/(2*area)
    lam, w = triangle_rule(10)
    phi, G = shapes(lam, grad)
    values, gradients = np.zeros((len(w), 7)), np.zeros((len(w), 7, 2))
    values[:, :4], gradients[:, :4] = phi, G
    A = np.zeros((7, 7))
    a = p.epsilon+xi
    for i in range(7):
        for j in range(7):
            A[i, j] = area*np.dot(w, a*np.sum(gradients[:, j]*gradients[:, i], axis=1)
                        +(gradients[:, j] @ np.asarray(p.b)+p.c*values[:, j])*values[:, i])
    t, w = np.polynomial.legendre.leggauss(5)
    t, w = (t+1)/2, w/2
    for iedge, jedge in EDGES:
        tangent = vertices[jedge]-vertices[iedge]
        length = np.linalg.norm(tangent)
        normal = np.array([tangent[1], -tangent[0]])/length
        q = np.dot(p.b, normal)
        bary = np.zeros((len(t), 3))
        bary[:, iedge], bary[:, jedge] = 1-t, t
        _, G = shapes(bary, grad)
        # Cada linha corresponde a uma função de teste ou de tentativa.
        h, trace, derivative = np.zeros((7, len(t))), np.zeros((7, len(t))), np.zeros((7, len(t)))
        h[:3], trace[4:], derivative[:4] = bary.T, bary.T, (G @ normal).T
        jump = h-trace
        for i in range(7):
            for j in range(7):
                integrand = (-a*derivative[j]*jump[i]-a*derivative[i]*jump[j]
                             +par.sigma*a/length*jump[j]*jump[i]
                             +jump[j]*(max(-q, 0)*h[i]-max(q, 0)*trace[i]))
                A[i, j] += length*np.dot(w, integrand)
    return A


def energy_identity(model, xi, U, trace):
    """Calcula as parcelas da identidade sem usar os blocos de interface."""
    p, par = model.problem, model.par
    value = energy = artificial = cross = artificial_cross = 0.
    matrices = model.matrices(xi)
    for k, tri in enumerate(model.triangles):
        local = np.r_[U[k], trace[tri]]
        value += local @ matrices[k] @ local
        phi, G = shapes(model.lam, model.grads[k])
        gE = np.einsum('i,qid->qd', U[k], G)
        uE = phi @ U[k]
        gnorm2 = model.areas[k]*np.dot(model.weights, np.sum(gE*gE, axis=1))
        a = p.epsilon+xi[k]
        energy += a*gnorm2+p.c*model.areas[k]*np.dot(model.weights, uE*uE)
        artificial += xi[k]*gnorm2
        for i, j in EDGES:
            vertices = model.points[tri]
            tangent = vertices[j]-vertices[i]
            length = np.linalg.norm(tangent)
            normal = np.array([tangent[1], -tangent[0]])/length
            bary = np.zeros((len(model.edge_t), 3))
            bary[:, i], bary[:, j] = 1-model.edge_t, model.edge_t
            _, G = shapes(bary, model.grads[k])
            jump = bary @ (U[k, :3]-trace[tri])
            dn = np.einsum('i,qid,d->q', U[k], G, normal)
            integral = length*np.dot(model.edge_weights, jump*jump)
            normal_integral = length*np.dot(model.edge_weights, dn*jump)
            energy += par.sigma*a/length*integral+.5*abs(np.dot(p.b, normal))*integral
            artificial += par.sigma*xi[k]/length*integral
            cross += a*normal_integral
            artificial_cross += xi[k]*normal_integral
    artificial_form = artificial-2*artificial_cross
    return dict(identity_error=abs(value-(energy-2*cross))/max(1., abs(value)),
                coercivity_margin=value-(1-np.sqrt(model.C_E.max()/par.sigma))*energy,
                artificial_nonnegativity=artificial_form)


def main():
    rng = np.random.default_rng(20261124)
    report = {}
    for n in (2, 3):
        model = HybridP1(n, smooth_problem(1e-4), Parameters(C_mu=.5))
        xi = rng.uniform(0., .03, model.n_elem)
        xi[::3] = 0.
        U, trace, residual = model.solve(xi)
        full_U, full_trace = complete_system(model, xi)
        discrepancy = max(float(np.max(abs(U-full_U))), float(np.max(abs(trace-full_trace))))
        direct = max(float(np.max(abs(direct_local_form(model, k, xi[k])-A)))
                     for k, A in enumerate(model.matrices(xi)))
        assert discrepancy < 2e-11, discrepancy
        assert direct < 2e-11, direct
        assert residual['primal_constraint_max'] == residual['trace_constraint_max'] == 0.
        random_U, random_trace = rng.normal(size=U.shape), rng.normal(size=trace.shape)
        random_U[model.fixed] = 0.
        random_trace[model.boundary] = 0.
        energy = energy_identity(model, xi, random_U, random_trace)
        assert energy['identity_error'] < 2e-12, energy
        assert energy['coercivity_margin'] > -1e-11, energy
        assert energy['artificial_nonnegativity'] > -1e-11, energy
        # Deve haver restrições em triângulos que tocam o bordo só num vértice.
        vertex_only = int(np.count_nonzero(model.fixed[:, :3].sum(axis=1) == 1))
        if n == 3:
            assert vertex_only > 0
        report[f'structured_n{n}'] = dict(condensation_vs_full_max=discrepancy,
                     direct_integration_matrix_max=direct, **residual, **energy,
                     vertex_only_elements=vertex_only,
                     no_free_primal_elements=int(np.count_nonzero(model.fixed[:, :3].all(axis=1))),
                     C_E_max=float(model.C_E.max()))
    # Dado não homogêneo afim: verifica os termos transferidos ao lado direito.
    exact = lambda x, y: 1+x+2*y
    exact_grad = lambda x, y: np.broadcast_to(np.array([1., 2.]), np.shape(x)+(2,))
    problem = Problem('verification_affine_nonhomogeneous', .2, (1., 1.), .4,
                      lambda x, y: 3+.4*exact(x, y), exact, exact, exact_grad)
    model = HybridP1(3, problem, Parameters(C_mu=.5))
    U, trace, residual = model.solve(np.zeros(model.n_elem))
    full_U, full_trace = complete_system(model, np.zeros(model.n_elem))
    expected = exact(model.points[model.triangles][:, :, 0], model.points[model.triangles][:, :, 1])
    report['nonhomogeneous_affine'] = dict(primal_exact_max=float(np.max(abs(U[:, :3]-expected))),
        bubble_max=float(np.max(abs(U[:, 3]))), trace_exact_max=float(np.max(abs(trace-exact(*model.points.T)))),
        condensed_full_max=float(max(np.max(abs(U-full_U)), np.max(abs(trace-full_trace)))),
        **residual, errors=errors(model, U, trace))
    assert report['nonhomogeneous_affine']['primal_exact_max'] < 1e-11
    assert report['nonhomogeneous_affine']['condensed_full_max'] < 1e-11
    assert report['nonhomogeneous_affine']['bubble_max'] < 1e-11
    # Confere a norma L2 do resíduo para um primal constante, gradiente zero.
    constant = np.full((model.n_elem, 3), 2.)
    actual = model.coefficient(constant)
    lam, w = triangle_rule(10)
    xy = np.einsum('qi,kid->kqd', lam, model.points[model.triangles])
    r = .4*2-problem.source(xy[:, :, 0], xy[:, :, 1])
    expected = .5*np.sqrt(model.areas)*np.sqrt(model.areas*(r*r @ w))/1e-5
    err = float(np.max(abs(actual-expected))/max(1., np.max(abs(expected))))
    assert err < 1e-12
    report['coefficient_zero_gradient_relative_error'] = err
    # CLI/arquivos: uma só atualização em malha pequena, sem inferir convergência.
    from run import iterate
    with tempfile.TemporaryDirectory() as td:
        small = HybridP1(2, smooth_problem(1e-4), Parameters(C_mu=.5, max_updates=1))
        smoke = iterate(small, Path(td)/'smoke')
        for name in ['protocol.json', 'initial.npz', 'solution.npz', 'xi_history.npz', 'history.csv', 'summary.json', 'DONE']:
            assert (Path(td)/'smoke'/name).exists()
        report['single_update_smoke'] = dict(auxiliary_solves=smoke['auxiliary_solves'],
              boundary_error=smoke['primal_constraint_max'],
              note='Teste de execução, não experimento de convergência.')
    out = Path(__file__).parent/'VERIFICACAO.json'
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
