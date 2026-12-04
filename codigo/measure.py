"""Erros do primal e energia física da tripla exata menos tripla discreta."""
import numpy as np
from hybrid_p1 import EDGES, shapes
from problem_data import triangle_rule


def errors(model, U, trace, order=16):
    p = model.problem
    if p.exact is None or p.exact_grad is None:
        return None
    lam, w = triangle_rule(order)
    l2 = h1_semi = diffusion = reaction = penalty = upwind = 0.
    for k, tri in enumerate(model.triangles):
        phi, G = shapes(lam, model.grads[k])
        xy = lam @ model.points[tri]
        u = p.exact(xy[:, 0], xy[:, 1])
        grad = p.exact_grad(xy[:, 0], xy[:, 1])
        eh = U[k, :3] @ lam.T-u
        gh = U[k, :3] @ model.grads[k]-grad
        eE = U[k] @ phi.T-u
        gE = np.einsum('i,qid->qd', U[k], G)-grad
        aw = model.areas[k]*w
        l2 += aw @ (eh*eh)
        h1_semi += aw @ np.sum(gh*gh, axis=1)
        diffusion += p.epsilon*(aw @ np.sum(gE*gE, axis=1))
        # b é constante nesta implementação, então rho=c.
        reaction += p.c*(aw @ (eE*eE))
        jump = U[k, :3]-trace[tri]
        vertices = model.points[tri]
        for i, j in EDGES:
            tangent = vertices[j]-vertices[i]
            length = np.linalg.norm(tangent)
            normal = np.array([tangent[1], -tangent[0]])/length
            moment = (jump[i]**2+jump[i]*jump[j]+jump[j]**2)/3
            penalty += model.par.sigma*p.epsilon*moment
            upwind += .5*abs(np.dot(p.b, normal))*length*moment
    return dict(L2=float(np.sqrt(l2)), H1_broken=float(np.sqrt(l2+h1_semi)),
                H1_broken_semi=float(np.sqrt(h1_semi)),
                energy_physical=float(np.sqrt(diffusion+reaction+penalty+upwind)),
                energy_diffusion_squared=float(diffusion),
                energy_reaction_squared=float(reaction),
                energy_penalty_squared=float(penalty),
                energy_upwind_squared=float(upwind), error_quadrature_order=order)
