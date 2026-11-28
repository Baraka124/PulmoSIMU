"""Explicit conforming fluid-solid reference interface. No inferred wall anatomy."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
from linear_solid_fem import audit

def match(fluid,solid,pairs):
    x,t,f=audit(*fluid);y,s,g=audit(*solid)
    if not isinstance(pairs,list) or not pairs or len(pairs)>12000 or any(not isinstance(p,list) or len(p)!=2 or any(type(k) is not int for k in p) for p in pairs):
        raise ValueError("Explicit fluid/solid boundary face pairs required")
    a,b=np.asarray(pairs,dtype=int).T
    if np.any(a<0) or np.any(a>=len(f)) or np.any(b<0) or np.any(b>=len(g)) or len(set(a))!=len(a) or len(set(b))!=len(b):raise ValueError("Invalid or repeated interface faces")
    mapping={};inverse={}
    for i,j in zip(a,b):
        xf=x[f[i]];ys=y[g[j]]
        distance=np.linalg.norm(xf[:,None,:]-ys[None,:,:],axis=2)
        k=distance.argmin(axis=1)
        if len(set(k))!=3 or np.max(distance[np.arange(3),k])>1e-7:
            raise ValueError("Interface must be geometrically conforming")
        nf=np.cross(xf[1]-xf[0],xf[2]-xf[0]);ns=np.cross(ys[1]-ys[0],ys[2]-ys[0])
        if np.dot(nf,ns)/(np.linalg.norm(nf)*np.linalg.norm(ns))>-.999999:
            raise ValueError("Interface normals must oppose")
        for fi,si in zip(f[i],g[j,k]):
            if mapping.get(int(fi),int(si))!=si or inverse.get(int(si),int(fi))!=fi:raise ValueError("Inconsistent interface node bijection")
            mapping[int(fi)]=int(si);inverse[int(si)]=int(fi)
    fn=np.array(sorted(mapping));sn=np.array([mapping[i] for i in fn])
    return {"fluid_faces":a,"solid_faces":b,"fluid_nodes":fn,"solid_nodes":sn}

def transfer(interface,fluid_faces,traction_on_fluid_Pa,area_m2,solid_node_count):
    a=interface["fluid_faces"];fn=interface["fluid_nodes"];sn=interface["solid_nodes"]
    f=np.asarray(fluid_faces);tr=np.asarray(traction_on_fluid_Pa,dtype=float);ar=np.asarray(area_m2,dtype=float)
    if tr.shape!=(len(f),3) or ar.shape!=(len(f),) or not np.isfinite(tr).all() or not np.isfinite(ar).all() or np.any(ar<=0):
        raise ValueError("Invalid fluid surface fields")
    face_force=-tr[a]*ar[a,None]
    lookup=dict(zip(fn.tolist(),sn.tolist()))
    loads=np.zeros((solid_node_count,3))
    for k in range(3):
        ids=np.array([lookup[int(i)] for i in f[a,k]])
        np.add.at(loads,ids,face_force/3)
    residual=loads.sum(axis=0)-face_force.sum(axis=0)
    if np.linalg.norm(residual)>1e-12*max(float(np.linalg.norm(face_force,axis=1).sum()),1e-15)+1e-15:
        raise ValueError("Interface force transfer failed")
    return loads,residual

def extend(nodes,tets,boundary,interface,solid_displacement_mm):
    x=np.asarray(nodes,dtype=float);t=np.asarray(tets);f=np.asarray(boundary)
    fn=interface["fluid_nodes"];sn=interface["solid_nodes"]
    d=np.asarray(solid_displacement_mm,dtype=float)[sn]
    if not np.isfinite(d).all():raise ValueError("Invalid interface displacement")
    fixed=np.unique(f);other=np.setdiff1d(np.arange(len(f)),interface["fluid_faces"])
    anchored=np.intersect1d(fn,np.unique(f[other]))
    if len(anchored) and np.max(np.abs(d[np.searchsorted(fn,anchored)]))>1e-7:
        raise ValueError("Interface seam must be fixed at rigid exterior")
    u=np.zeros_like(x);u[fn]=d
    v=x[t];D=v[:,1:]-v[:,:1];vol=np.linalg.det(D)/6
    G=np.empty((len(t),4,3));G[:,1:]=np.swapaxes(np.linalg.inv(D),1,2);G[:,0]=-G[:,1:].sum(axis=1)
    k=vol[:,None,None]*np.einsum("eia,eja->eij",G,G)
    K=coo_matrix((k.ravel(),(np.broadcast_to(t[:,:,None],k.shape).ravel(),np.broadcast_to(t[:,None,:],k.shape).ravel())),shape=(len(x),len(x))).tocsr()
    free=np.setdiff1d(np.arange(len(x)),fixed)
    if len(free):u[free]=spsolve(K[free][:,free].tocsc(),-K[free][:,fixed]@u[fixed])
    moved=x+u
    dv=moved[t];ratio=np.linalg.det(dv[:,1:]-dv[:,:1])/(6*vol)
    if not np.isfinite(u).all() or not np.isfinite(ratio).all() or np.min(ratio)<=.2:
        raise ValueError("Fluid mesh motion exceeds positive-Jacobian budget")
    return u,float(ratio.min())
