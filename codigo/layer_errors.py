"""Integração dos erros em faixas de quadratura; não muda a malha de EF."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from hybrid_p1 import EDGES, shapes


def adapted_rule(vertices, eps, order, both_layers):
    z, w = leggauss(order)
    x0, x1 = vertices[:, 0].min(), vertices[:, 0].max()
    levels = 1-eps*np.arange(41)
    xcuts = np.unique(np.r_[x0, levels[(levels>x0)&(levels<x1)], x1])
    edges = [(i,j) for i,j in EDGES if abs(vertices[i,0]-vertices[j,0])>1e-14]
    if len(edges) != 2:
        raise ValueError('Regra de erro das camadas requer os triângulos estruturados salvos.')
    coords, weights = [], []
    for a, b in zip(xcuts[:-1], xcuts[1:]):
        xs = (a+b)/2+(b-a)/2*z
        bounds = np.array([vertices[i,1]+(xs-vertices[i,0])*(vertices[j,1]-vertices[i,1])/(vertices[j,0]-vertices[i,0]) for i,j in edges])
        for x, wx, lo, hi in zip(xs, w*(b-a)/2, bounds.min(0), bounds.max(0)):
            ycuts = np.unique(np.r_[lo, levels[(levels>lo)&(levels<hi)], hi]) if both_layers else np.array([lo,hi])
            ys = ((ycuts[:-1]+ycuts[1:])[:,None]/2+np.diff(ycuts)[:,None]/2*z).ravel()
            wy = (np.diff(ycuts)[:,None]/2*w).ravel()*wx
            coords.append(np.column_stack((np.full_like(ys,x),ys)));weights.append(wy)
    return np.concatenate(coords), np.concatenate(weights)


def errors(model, U, trace, order):
    p = model.problem
    l2 = h1 = gE2 = eE2 = penalty = upwind = 0.
    for k,tri in enumerate(model.triangles):
        v=model.points[tri]
        xy,w=adapted_rule(v,p.epsilon,order,p.name=='paper')
        J=np.column_stack((v[1]-v[0],v[2]-v[0]));r=(xy-v[0])@np.linalg.inv(J).T
        bary=np.column_stack((1-r.sum(1),r));phi,G=shapes(bary,model.grads[k])
        ue=p.exact(xy[:,0],xy[:,1]);ge=p.exact_grad(xy[:,0],xy[:,1])
        eh=bary@U[k,:3]-ue;gh=U[k,:3]@model.grads[k]-ge
        eE=phi@U[k]-ue;gE=np.einsum('i,qid->qd',U[k],G)-ge
        l2+=w@(eh*eh);h1+=w@np.sum(gh*gh,axis=1);eE2+=w@(eE*eE);gE2+=w@np.sum(gE*gE,axis=1)
        jump=U[k,:3]-trace[tri]
        for i,j in EDGES:
            t=v[j]-v[i];length=np.linalg.norm(t);normal=np.array([t[1],-t[0]])/length
            moment=(jump[i]**2+jump[i]*jump[j]+jump[j]**2)/3
            penalty+=model.par.sigma*p.epsilon*moment
            upwind+=.5*abs(np.dot(p.b,normal))*length*moment
    return dict(L2=float(np.sqrt(l2)),H1_broken=float(np.sqrt(l2+h1)),H1_broken_semi=float(np.sqrt(h1)),
       energy_physical=float(np.sqrt(p.epsilon*gE2+p.c*eE2+penalty+upwind)),
       energy_diffusion_squared=float(p.epsilon*gE2),energy_reaction_squared=float(p.c*eE2),
       energy_penalty_squared=float(penalty),energy_upwind_squared=float(upwind),error_quadrature_order=order)
