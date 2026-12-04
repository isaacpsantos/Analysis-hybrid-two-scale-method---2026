"""Same error integrands; vertical integration slabs also handle general triangles."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from hybrid_p1 import EDGES
import layer_errors

def adapted_rule(vertices,eps,order,both_layers):
 z,w=leggauss(order);x0,x1=vertices[:,0].min(),vertices[:,0].max();levels=1-eps*np.arange(41)
 cuts=np.unique(np.r_[vertices[:,0],levels[(levels>x0)&(levels<x1)]])
 coords=[];weights=[]
 for a,b in zip(cuts[:-1],cuts[1:]):
  if b-a<1e-15:continue
  mid=(a+b)/2
  edges=[(i,j) for i,j in EDGES if min(vertices[i,0],vertices[j,0])<mid<max(vertices[i,0],vertices[j,0])]
  if len(edges)!=2:raise ValueError('Invalid triangle slab')
  xs=mid+(b-a)/2*z
  bounds=np.array([vertices[i,1]+(xs-vertices[i,0])*(vertices[j,1]-vertices[i,1])/(vertices[j,0]-vertices[i,0]) for i,j in edges])
  for x,wx,lo,hi in zip(xs,w*(b-a)/2,bounds.min(0),bounds.max(0)):
   yc=np.unique(np.r_[lo,levels[(levels>lo)&(levels<hi)],hi]) if both_layers else np.array([lo,hi])
   ys=((yc[:-1]+yc[1:])[:,None]/2+np.diff(yc)[:,None]/2*z).ravel();wy=(np.diff(yc)[:,None]/2*w).ravel()*wx
   coords.append(np.column_stack((np.full_like(ys,x),ys)));weights.append(wy)
 xy,w=np.concatenate(coords),np.concatenate(weights)
 area=abs(np.linalg.det(np.column_stack((vertices[1]-vertices[0],vertices[2]-vertices[0]))))/2
 assert abs(w.sum()-area)<1e-10*area
 return xy,w
layer_errors.adapted_rule=adapted_rule
errors=layer_errors.errors
