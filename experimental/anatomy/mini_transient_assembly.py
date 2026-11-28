"""Shared dimensionless MINI assembly for transient fluid experiments."""
import numpy as np
from scipy.sparse import coo_matrix,kron,eye

def assemble(x,t,f,L):
    z=(x-x.mean(axis=0))*1e-3/L
    n=len(x);nt=len(t);nv=n+nt
    v=z[t];D=v[:,1:]-v[:,:1]
    vol=np.linalg.det(D)/6
    G=np.empty((nt,4,3))
    G[:,1:]=np.swapaxes(np.linalg.inv(D),1,2)
    G[:,0]=-G[:,1:].sum(axis=1)
    # Exact polynomial integrals for b=256 lambda0 lambda1 lambda2 lambda3.
    # H_ab = integral (partial_a b)(partial_b b).
    H=(256.**2*24/362880)*vol[:,None,None]*np.einsum("eia,eib->eab",G,G)
    int_b=256.*6/5040*vol
    # Symmetric-gradient viscous bilinear form: 2 epsilon(u):epsilon(v).
    dot=np.einsum("eia,eja->eij",G,G)
    rows=[];cols=[];values=[]
    for a in range(3):
        for b in range(3):
            local=vol[:,None,None]*(dot*(a==b)+G[:,:,b,None]*G[:,None,:,a])
            rows.append(np.broadcast_to(3*t[:,:,None]+a,local.shape).ravel())
            cols.append(np.broadcast_to(3*t[:,None,:]+b,local.shape).ravel())
            values.append(local.ravel())
            rows.append(3*(n+np.arange(nt))+a);cols.append(3*(n+np.arange(nt))+b)
            values.append(H[:,a,b]+(a==b)*np.trace(H,axis1=1,axis2=2))
    A=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(3*nv,3*nv)).tocsr()
    del rows,cols,values
    # B[p,u]=integral p div(u); bubble coupling by integration by parts.
    rows=[];cols=[];values=[]
    for a in range(3):
        local=np.broadcast_to(vol[:,None,None]*G[:,None,:,a]/4,(nt,4,4))
        rows.append(np.broadcast_to(t[:,:,None],local.shape).ravel())
        cols.append(np.broadcast_to(3*t[:,None,:]+a,local.shape).ravel());values.append(local.ravel())
        rows.append(t.ravel());cols.append(np.repeat(3*(n+np.arange(nt))+a,4))
        values.append((-int_b[:,None]*G[:,:,a]).ravel())
    B=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(n,3*nv)).tocsr()
    del rows,cols,values
    tri=z[f];av=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])/2
    ids=np.column_stack([t,n+np.arange(nt)])
    # Exact integrals of barycentric polynomials on tetrahedra.
    local=np.full((5,5),1/20.)
    local[np.arange(4),np.arange(4)]=1/10.
    local[:4,4]=local[4,:4]=256.*6/5040/4
    local[4,4]=256.**2*96/39916800
    mass=vol[:,None,None]*local
    rows=np.broadcast_to(ids[:,:,None],mass.shape);cols=np.broadcast_to(ids[:,None,:],mass.shape)
    M=kron(coo_matrix((mass.ravel(),(rows.ravel(),cols.ravel())),shape=(nv,nv)).tocsr(),eye(3,format="csr"),format="csr")
    return A,B,M,G,H,vol,av
