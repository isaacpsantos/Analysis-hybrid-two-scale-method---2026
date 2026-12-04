"""P1 + bolha cúbica, traço contínuo P1 e Dirichlet variacional em ambos.

Convenção: teste nas linhas, tentativa nas colunas. Coeficientes físicos
constantes em [0,1]^2; c>=0. A lei artificial é a do artigo atual, sem sensor,
cutoff, referência global, teto ou fator adicional nos elementos de saída.
"""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigvalsh
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from problem_data import mesh_square, triangle_rule

EDGES = ((0, 1), (1, 2), (2, 0))


@dataclass(frozen=True)
class Parameters:
    C_mu: float
    sigma: float = 36.0
    tau_R: float = 1.e-5
    quadrature_order: int = 8
    edge_quadrature_order: int = 3
    relaxation: float = 0.5
    tolerance_primal: float = 1.e-4
    max_updates: int = 2000

    def __post_init__(self):
        if not np.isfinite([self.C_mu, self.sigma, self.tau_R,
                            self.relaxation, self.tolerance_primal]).all():
            raise ValueError('Parâmetros não finitos.')
        if self.C_mu <= 0 or self.sigma <= 0 or self.tau_R <= 0:
            raise ValueError('C_mu, sigma e tau_R devem ser positivos.')
        if not 0 < self.relaxation <= 1 or self.tolerance_primal <= 0:
            raise ValueError('Relaxação ou tolerância inválida.')
        if self.quadrature_order < 4 or self.edge_quadrature_order < 3:
            raise ValueError('Quadratura insuficiente para os blocos polinomiais.')
        if self.max_updates < 1:
            raise ValueError('max_updates deve ser positivo.')


def shapes(bary, gradients):
    """Valores e gradientes de (l1,l2,l3,27*l1*l2*l3)."""
    phi = np.column_stack((bary, 27*np.prod(bary, axis=1)))
    G = np.empty((len(bary), 4, 2))
    G[:, :3] = gradients
    G[:, 3] = 27*(bary[:, 1, None]*bary[:, 2, None]*gradients[0]
                    + bary[:, 0, None]*bary[:, 2, None]*gradients[1]
                    + bary[:, 0, None]*bary[:, 1, None]*gradients[2])
    return phi, G


class HybridP1:
    def __init__(self, n, problem, parameters, mesh=None, quadrature=None):
        self.problem, self.par = problem, parameters
        if problem.epsilon <= 0 or problem.c < 0:
            raise ValueError('Requer epsilon>0, b constante e c>=0 constantes.')
        if mesh is None:
            points, triangles, _ = mesh_square(n)
        else:
            points, triangles = mesh
        points = np.array(points, float, copy=True)
        triangles = np.array(triangles, int, copy=True)
        if points.ndim != 2 or points.shape[1] != 2 or triangles.ndim != 2 or triangles.shape[1] != 3:
            raise ValueError('Malha triangular bidimensional esperada.')
        if not np.isfinite(points).all() or triangles.min() < 0 or triangles.max() >= len(points):
            raise ValueError('Malha inválida.')
        # Compactação explícita: não deixa vértices sem elemento no sistema do traço.
        used, inv = np.unique(triangles, return_inverse=True)
        self.points, self.triangles = points[used], inv.reshape(triangles.shape)
        vertices = self.points[self.triangles]
        J = np.stack((vertices[:, 1]-vertices[:, 0],
                      vertices[:, 2]-vertices[:, 0]), axis=2)
        if np.any(np.linalg.det(J) <= 0):
            raise ValueError('Triângulos devem ter orientação anti-horária.')
        self.areas = np.linalg.det(J)/2
        self.grads = np.array([[-1., -1.], [1., 0.], [0., 1.]]) @ np.linalg.inv(J)
        self.n_elem = len(self.triangles)
        all_edges = np.concatenate([self.triangles[:, [i, j]] for i, j in EDGES])
        unique, counts = np.unique(np.sort(all_edges, axis=1), axis=0, return_counts=True)
        if np.any(counts > 2):
            raise ValueError('Aresta não conforme: mais de dois elementos.')
        boundary_edges = unique[counts == 1]
        self.boundary = np.zeros(len(self.points), bool)
        self.boundary[boundary_edges.ravel()] = True
        self.free_trace = np.flatnonzero(~self.boundary)
        self.g = np.asarray(problem.boundary(self.points[:, 0], self.points[:, 1]), float)
        if self.g.shape != (len(self.points),) or not np.isfinite(self.g[self.boundary]).all():
            raise ValueError('Dado de Dirichlet nodal inválido.')
        # Todas as incidências dos vértices externos, mesmo sem aresta externa.
        self.fixed = np.zeros((self.n_elem, 4), bool)
        self.fixed[:, :3] = self.boundary[self.triangles]
        self.prescribed = np.zeros((self.n_elem, 4))
        self.prescribed[:, :3] = np.where(self.fixed[:, :3], self.g[self.triangles], 0.)
        self.mu = np.sqrt(self.areas)
        if quadrature is None:
            self.lam, self.weights = triangle_rule(parameters.quadrature_order)
            self.quadrature_name = 'Duffy Gauss8, igual à referência'
        else:
            self.lam, self.weights = (np.array(x, float, copy=True) for x in quadrature)
            if self.lam.shape != (len(self.weights), 3) or not np.allclose(self.lam.sum(1), 1):
                raise ValueError('Quadratura triangular inválida.')
            if np.min(self.weights) < 0 or not np.isclose(self.weights.sum(), 1):
                raise ValueError('Pesos da quadratura inválidos.')
            self.quadrature_name = 'sete pontos preservados de integration_data.npz'

        t, we = np.polynomial.legendre.leggauss(parameters.edge_quadrature_order)
        self.edge_t, self.edge_weights = (t+1)/2, we/2
        self.volume = np.zeros((self.n_elem, 7, 7))
        self.interface = np.zeros_like(self.volume)
        self.physical = np.zeros_like(self.volume)
        self.load = np.zeros((self.n_elem, 7))
        self.C_E = np.empty(self.n_elem)
        self._assemble()
        self.h_max = float(max(np.linalg.norm(vertices[:, j]-vertices[:, i], axis=1).max()
                               for i, j in EDGES))
        if parameters.sigma <= self.C_E.max():
            raise ValueError(f'sigma={parameters.sigma} não supera C_E máximo={self.C_E.max():.12g}.')

    def _assemble(self):
        p, par = self.problem, self.par
        for k, tri in enumerate(self.triangles):
            vertices = self.points[tri]
            phi, G = shapes(self.lam, self.grads[k])
            w = self.areas[k]*self.weights
            diffusion = np.einsum('q,qid,qjd->ij', w, G, G)
            self.volume[k, :4, :4] = diffusion
            self.physical[k, :4, :4] = np.einsum(
                'q,qi,qj->ij', w, phi, np.einsum('qjd,d->qj', G, p.b))
            self.physical[k, :4, :4] += p.c*np.einsum('q,qi,qj->ij', w, phi, phi)
            xy = self.lam @ vertices
            f = np.broadcast_to(p.source(xy[:, 0], xy[:, 1]), (len(w),))
            self.load[k, :4] = np.einsum('q,qi,q->i', w, phi, f)
            trace_gradient = np.zeros((4, 4))
            for i, j in EDGES:
                tangent = vertices[j]-vertices[i]
                length = np.linalg.norm(tangent)
                normal = np.array([tangent[1], -tangent[0]])/length
                bary = np.zeros((len(self.edge_t), 3))
                bary[:, i], bary[:, j] = 1-self.edge_t, self.edge_t
                _, edge_G = shapes(bary, self.grads[k])
                jump, dn, upwind_test = (np.zeros((len(bary), 7)) for _ in range(3))
                jump[:, :3], jump[:, 4:] = bary, -bary
                dn[:, :4] = edge_G @ normal
                edge_w = length*self.edge_weights
                self.interface[k] += (-dn.T @ (edge_w[:, None]*jump)
                    -jump.T @ (edge_w[:, None]*dn)
                    + par.sigma/length*jump.T @ (edge_w[:, None]*jump))
                q = float(np.dot(p.b, normal))
                upwind_test[:, :3] = max(-q, 0)*bary
                upwind_test[:, 4:] = -max(q, 0)*bary
                self.physical[k] += upwind_test.T @ (edge_w[:, None]*jump)
                trace_gradient += length*dn[:, :4].T @ (edge_w[:, None]*dn[:, :4])
            # Elimina apenas a direção constante; (l1,l2,bolha) gera os gradientes.
            select = [0, 1, 3]
            self.C_E[k] = eigvalsh(trace_gradient[np.ix_(select, select)],
                                    diffusion[np.ix_(select, select)])[-1]

    def matrices(self, xi):
        xi = np.broadcast_to(np.asarray(xi, float), (self.n_elem,))
        if not np.isfinite(xi).all() or np.any(xi < 0):
            raise ValueError('Coeficientes artificiais devem ser finitos e não negativos.')
        # a_K=s_K=epsilon+xi_K: mesma difusão no interior e nas interfaces.
        return self.physical + (self.problem.epsilon+xi[:, None, None])*(self.volume+self.interface)

    def coefficient(self, uh):
        """Normas L2 por integração Duffy8; só o primal entra no resíduo."""
        grad = np.einsum('ki,kid->kd', uh, self.grads)
        xy = np.einsum('qi,kid->kqd', self.lam, self.points[self.triangles])
        r = ((grad @ np.asarray(self.problem.b))[:, None]
             + self.problem.c*(uh @ self.lam.T)
             - self.problem.source(xy[:, :, 0], xy[:, :, 1]))
        rnorm = np.sqrt(self.areas*np.einsum('q,kq->k', self.weights, r*r))
        gnorm = np.sqrt(self.areas)*np.linalg.norm(grad, axis=1)
        return self.par.C_mu*self.mu*rnorm/(gnorm+self.par.tau_R)

    def solve(self, xi):
        """Impõe Dirichlet, elimina bolha, elimina primal livre e recupera ambos."""
        matrices = self.matrices(xi)
        schur, rhs, recover = [], [], []
        for k, A in enumerate(matrices):
            free = np.flatnonzero(~self.fixed[k, :3])
            reduced = self.load[k]-A[:, :4] @ self.prescribed[k]
            Dbb = A[3, 3]
            if not np.isfinite(Dbb) or Dbb <= 0:
                raise RuntimeError('Bloco local de bolha não positivo.')
            # Primeiro Schur: elimina a única bolha, conservando todos os fluxos.
            Ahb, Abh = A[free, 3], A[3, free]
            AbL, ALb = A[3, 4:], A[4:, 3]
            At = A[np.ix_(free, free)]-np.outer(Ahb, Abh)/Dbb
            Bt = A[free, 4:]-np.outer(Ahb, AbL)/Dbb
            Ct = A[4:, free]-np.outer(ALb, Abh)/Dbb
            Dt = A[4:, 4:]-np.outer(ALb, AbL)/Dbb
            fh = reduced[free]-Ahb*reduced[3]/Dbb
            fL = reduced[4:]-ALb*reduced[3]/Dbb
            # Segundo Schur: só envolve coeficientes primais livres.
            if free.size:
                response = np.linalg.solve(At, np.column_stack((Bt, fh)))
                schur.append(Dt-Ct @ response[:, :3])
                rhs.append(fL-Ct @ response[:, 3])
            else:
                response = np.empty((0, 4))
                schur.append(Dt)
                rhs.append(fL)
            recover.append((free, response, Dbb, Abh, AbL, reduced[3]))
        ids = self.triangles
        rows, cols = np.broadcast_arrays(ids[:, :, None], ids[:, None, :])
        S = coo_matrix((np.asarray(schur).ravel(), (rows.ravel(), cols.ravel())),
                       shape=(len(self.points), len(self.points))).tocsr()
        F = np.zeros(len(self.points))
        np.add.at(F, ids.ravel(), np.asarray(rhs).ravel())
        trace = np.where(self.boundary, self.g, 0.)
        if self.free_trace.size:
            trace[self.free_trace] = spsolve(S[self.free_trace][:, self.free_trace],
                                            (F-S @ trace)[self.free_trace])
        U = self.prescribed.copy()
        for k, (free, response, Dbb, Abh, AbL, fb) in enumerate(recover):
            U[k, free] = response[:, 3]-response[:, :3] @ trace[ids[k]]
            U[k, 3] = (fb-Abh @ U[k, free]-AbL @ trace[ids[k]])/Dbb
        # Sem sobrescrita após a recuperação. Valores prescritos já estavam em ud.
        diagnostics = self.residuals(U, trace, xi)
        if not np.isfinite(U).all() or not np.isfinite(trace).all() or diagnostics['linear_relative'] > 1e-8:
            raise RuntimeError(f'Falha na solução linear restrita: {diagnostics}')
        return U, trace, diagnostics

    def residuals(self, U, trace, xi):
        local = np.column_stack((U, trace[self.triangles]))
        r = np.einsum('kij,kj->ki', self.matrices(xi), local)-self.load
        rt = np.zeros(len(trace))
        np.add.at(rt, self.triangles.ravel(), r[:, 4:].ravel())
        rh = r[:, :3][~self.fixed[:, :3]]
        rb, rl = r[:, 3], rt[self.free_trace]
        full = np.concatenate((rh, rb, rl))
        norm = float(np.linalg.norm(full))
        data_scale = max(1., float(np.linalg.norm(self.load)))
        return dict(linear_absolute=norm, linear_relative=norm/data_scale,
                    primal_free_absolute=float(np.linalg.norm(rh)),
                    bubble_absolute=float(np.linalg.norm(rb)),
                    trace_free_absolute=float(np.linalg.norm(rl)),
                    primal_constraint_max=float(np.max(abs(U[self.fixed]-self.prescribed[self.fixed]), initial=0)),
                    trace_constraint_max=float(np.max(abs(trace[self.boundary]-self.g[self.boundary]), initial=0)))
