"""Os dois problemas manufaturados já definidos e utilizados no artigo."""
import numpy as np
from problem_data import Problem, smooth_problem


def problem_for(name):
    if name == 'smooth':
        return smooth_problem(1e-4)
    eps = 1e-4 if name == 'sine' else 1e-5
    den, e0 = -np.expm1(-1/eps), np.exp(-1/eps)
    def q(t):
        return t-(np.exp((t-1)/eps)-e0)/den
    def dq(t):
        return 1-np.exp((t-1)/eps)/(eps*den)
    if name == 'sine':
        exact = lambda x, y: q(x)*np.sin(np.pi*y)
        grad = lambda x, y: np.stack((dq(x)*np.sin(np.pi*y), np.pi*q(x)*np.cos(np.pi*y)), axis=-1)
        source = lambda x, y: (1+eps*np.pi**2*q(x))*np.sin(np.pi*y)
        b = (1., 0.)
    elif name == 'paper':
        exact = lambda x, y: q(x)*q(y)
        grad = lambda x, y: np.stack((dq(x)*q(y), q(x)*dq(y)), axis=-1)
        source = lambda x, y: q(x)+q(y)
        b = (1., 1.)
    else:
        raise ValueError(name)
    return Problem(name, eps, b, 0., source, lambda x, y: np.zeros_like(x), exact, grad)
