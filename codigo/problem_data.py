"""Utilidades preservadas da implementação anterior; nenhum solver legado."""

from dataclasses import dataclass

import numpy as np

from numpy.polynomial.legendre import leggauss

@dataclass
class Problem:
    name: str
    epsilon: float
    b: tuple
    c: float
    source: object
    boundary: object
    exact: object = None
    exact_grad: object = None
    corner_convention: str = 'dados compatíveis nos cantos'

def triangle_rule(order=8):
    """Gauss via Duffy: pesos normalizados, soma 1; integra no triângulo.
    As matrizes polinomiais são exatas até arredondamento para order>=4.
    Fonte e erros não polinomiais são integrados numericamente.
    """
    x, w = leggauss(order)
    x, w = (x+1)/2, w/2
    r, s = np.meshgrid(x, x, indexing='ij')
    wr, ws = np.meshgrid(w, w, indexing='ij')
    lam = np.stack([1-r, r*(1-s), r*s], axis=-1).reshape(-1, 3)
    weights = (2*r*wr*ws).ravel()
    return lam, weights

def mesh_square(n):
    if int(n) != n or n < 2:
        raise ValueError('n deve ser inteiro >= 2')
    n = int(n)
    x, y = np.meshgrid(np.linspace(0, 1, n+1), np.linspace(0, 1, n+1))
    points = np.column_stack([x.ravel(), y.ravel()])
    triangles = []
    # Mesma diagonal de buildElements.m: inferior esquerdo -> superior direito.
    for j in range(n):
        for i in range(n):
            v = j*(n+1)+i
            triangles += [[v, v+1, v+n+2], [v, v+n+2, v+n+1]]
    triangles = np.asarray(triangles, dtype=int)
    boundary = np.any(np.isclose(points, 0) | np.isclose(points, 1), axis=1)
    return points, triangles, boundary

def smooth_problem(epsilon=1.e-8):
    def exact(x, y):
        return np.sin(np.pi*x)*np.sin(np.pi*y)
    def grad(x, y):
        return np.stack([np.pi*np.cos(np.pi*x)*np.sin(np.pi*y),
                         np.pi*np.sin(np.pi*x)*np.cos(np.pi*y)], axis=-1)
    def source(x, y):
        g = grad(x, y)
        return (2*epsilon*np.pi**2+1)*exact(x, y)+g[..., 0]+g[..., 1]
    return Problem('smooth', epsilon, (1., 1.), 1., source,
                   lambda x, y: np.zeros_like(x), exact, grad)

def ramp_problem(epsilon=1.e-8):
    return Problem('ramp', epsilon, (1., 0.), 0.,
                   lambda x, y: np.ones_like(x), lambda x, y: np.zeros_like(x))
