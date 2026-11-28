"""Dimensionless advective form integral phi_i (w dot grad phi_j).
Includes all four vertex basis functions and the tetrahedral bubble.
"""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.sparse import coo_matrix,kron,eye

def quadrature():
    z,w=leggauss(7);z=(z+1)/2;w=w/2
    a,b,c=np.meshgrid(z,z,z,indexing="ij")
    wa,wb,wc=np.meshgrid(w,w,w,indexing="ij")
    l=np.stack([1-a,a*(1-b),a*b*(1-c),a*b*c],axis=-1).reshape(-1,4)
    # Duffy cube to tetrahedron, normalized weights sum to one.
    q=(6*wa*wb*wc*a*a*b).ravel()
    phi=np.column_stack([l,256*np.prod(l,axis=1)])
    d=np.column_stack([256*np.prod(l[:,[j for j in range(4) if j!=i]],axis=1) for i in range(4)])
    return q,phi,d

def assemble(t,G,vol,n,velocity):
    if len(t)>2000:raise ValueError("Nonlinear MINI prototype limited to 2000 tetrahedra")
    w=np.asarray(velocity,dtype=float)
    if w.shape!=(n+len(t),3) or not np.isfinite(w).all():raise ValueError("Invalid advecting field")
    q,phi,d=quadrature()
    ids=np.column_stack([t,n+np.arange(len(t))])
    blocks=[]
    for lo in range(0,len(t),48):
        hi=min(lo+48,len(t));g=G[lo:hi];local=w[ids[lo:hi]]
        adv=np.einsum("qi,eia->eqa",phi,local)
        grad_b=np.einsum("qi,eia->eqa",d,g)
        adv_grad=np.concatenate([np.einsum("eqa,eja->eqj",adv,g),np.sum(adv*grad_b,axis=-1)[...,None]],axis=-1)
        blocks.append(vol[lo:hi,None,None]*np.einsum("q,qi,eqj->eij",q,phi,adv_grad,optimize=True))
    c=np.concatenate(blocks)
    rows=np.broadcast_to(ids[:,:,None],c.shape);cols=np.broadcast_to(ids[:,None,:],c.shape)
    scalar=coo_matrix((c.ravel(),(rows.ravel(),cols.ravel())),shape=(n+len(t),n+len(t))).tocsr()
    return kron(scalar,eye(3,format="csr"),format="csr")
