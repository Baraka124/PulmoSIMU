"""Small-strain, isotropic, compressible linear elastic P1 tetrahedral FEM.
Explicit material parameters, displacement constraints and reference-surface loads.
No inferred tissue properties or physiological boundary conditions.
"""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from surface_topology import topology

def audit(nodes,tets,boundary):
    x=np.asarray(nodes,dtype=float);t=np.asarray(tets);f=np.asarray(boundary)
    if x.ndim!=2 or x.shape[1]!=3 or not 4<=len(x)<=20000 or not np.isfinite(x).all() or t.ndim!=2 or t.shape[1]!=4 or not 1<=len(t)<=12000 or f.ndim!=2 or f.shape[1]!=3 or not len(f):
        raise ValueError("Bounded finite tetrahedral mesh required")
    if any(not np.issubdtype(v.dtype,np.integer) or np.any(v<0) or np.any(v>=len(x)) for v in (t,f)):
        raise ValueError("Invalid mesh indices")
    if len(np.unique(t))!=len(x) or len(np.unique(np.sort(t,axis=1),axis=0))!=len(t):raise ValueError("Unused nodes or duplicate elements")
    D=x[t[:,1:]]-x[t[:,0,None]]
    if np.any(np.linalg.det(D)<=1e-12):raise ValueError("Nonpositive element orientation")
    faces=t[:,[[1,2,3],[0,3,2],[0,1,3],[0,2,1]]].reshape(-1,3)
    keys=np.sort(faces,axis=1);order=np.lexsort((keys[:,2],keys[:,1],keys[:,0]))
    sorted_keys=keys[order];starts=np.r_[0,np.flatnonzero(np.any(sorted_keys[1:]!=sorted_keys[:-1],axis=1))+1]
    counts=np.diff(np.r_[starts,len(order)])
    expected=faces[order[starts[counts==1]]]
    k=np.sort(f,axis=1);fo=np.lexsort((k[:,2],k[:,1],k[:,0]))
    def parity(v):return ((v[:,0]>v[:,1]).astype(int)+(v[:,0]>v[:,2])+(v[:,1]>v[:,2]))%2
    if np.any(counts>2) or f.shape!=expected.shape or not np.array_equal(k[fo],np.sort(expected,axis=1)) or not np.array_equal(parity(f[fo]),parity(expected)):
        raise ValueError("Exterior identity or orientation mismatch")
    pairs=starts[counts==2];a,b=order[pairs],order[pairs+1]
    if np.any(parity(faces[a])==parity(faces[b])):raise ValueError("Internal face orientation mismatch")
    graph=coo_matrix((np.ones(len(a)),(a//4,b//4)),shape=(len(t),len(t))).tocsr()
    if connected_components(graph,directed=False,return_labels=False)!=1 or not topology(x,f)["closed_oriented_edge_vertex_manifold"]:
        raise ValueError("Single manifold face-connected solid required")
    return x,t.astype(np.int64),f.astype(np.int64)

def solve(nodes_mm,tets,boundary,*,young_modulus_Pa,poisson_ratio,constraints,tractions,body_force_N_m3=(0.,0.,0.),nodal_forces_N=None):
    x,t,f=audit(nodes_mm,tets,boundary);n=len(x);nt=len(t)
    def material(value,lo,hi):
        a=np.asarray(value,dtype=float)
        if a.ndim==0:a=np.full(nt,float(a))
        if a.shape!=(nt,) or not np.isfinite(a).all() or np.any(a<lo) or np.any(a>hi):raise ValueError("Material outside supported range")
        return a
    E=material(young_modulus_Pa,1.,1e12);nu=material(poisson_ratio,-.49,.45)
    mu=E/(2*(1+nu));lam=E*nu/((1+nu)*(1-2*nu))
    L=float(np.max(np.ptp(x,axis=0)))*1e-3;z=(x-x.mean(axis=0))*1e-3/L
    # Scale to unit characteristic length and stiffness for the sparse solve.
    Es=float(np.max(E));D=z[t[:,1:]]-z[t[:,0,None]]
    vol=np.linalg.det(D)/6
    G=np.empty((nt,4,3));G[:,1:]=np.swapaxes(np.linalg.inv(D),1,2);G[:,0]=-G[:,1:].sum(axis=1)
    dot=np.einsum("eia,eja->eij",G,G)
    rows=[];cols=[];values=[]
    for a in range(3):
        for b in range(3):
            local=vol[:,None,None]*((mu/Es)[:,None,None]*(dot*(a==b)+G[:,:,b,None]*G[:,None,:,a])+(lam/Es)[:,None,None]*G[:,:,a,None]*G[:,None,:,b])
            rows.append(np.broadcast_to(3*t[:,:,None]+a,local.shape).ravel())
            cols.append(np.broadcast_to(3*t[:,None,:]+b,local.shape).ravel())
            values.append(local.ravel())
    K=coo_matrix((np.concatenate(values),(np.concatenate(rows),np.concatenate(cols))),shape=(3*n,3*n)).tocsr()
    if not isinstance(constraints,list) or not constraints:raise ValueError("Explicit displacement constraints required")
    fixed={}
    for c in constraints:
        if set(c)!={"node_id","component","displacement_mm"}:raise ValueError("Explicit nodal component constraint required")
        i,a,v=c["node_id"],c["component"],c["displacement_mm"]
        if type(i) is not int or not 0<=i<n or type(a) is not int or a not in (0,1,2) or not np.isfinite(v) or abs(v)*1e-3>L or 3*i+a in fixed:
            raise ValueError("Invalid or duplicate constraint")
        fixed[3*i+a]=v*1e-3/L
    constrained=np.array(sorted(fixed),dtype=int)
    rigid=np.zeros((n,3,6));rigid[:,:,:3]=np.eye(3)
    for k in range(3):rigid[:,:,3+k]=np.cross(np.eye(3)[k],z)
    if np.linalg.matrix_rank(rigid.reshape(3*n,6)[constrained],tol=1e-9)!=6:raise ValueError("Constraints do not remove six rigid body modes")
    u=np.zeros(3*n);u[constrained]=[fixed[k] for k in constrained]
    rhs=np.zeros((n,3));body=np.asarray(body_force_N_m3,dtype=float)
    if body.shape!=(3,) or not np.isfinite(body).all() or np.any(np.abs(body)>1e12):raise ValueError("Invalid body force")
    for k in range(4):np.add.at(rhs,t[:,k],vol[:,None]*body*L/Es/4)
    if not isinstance(tractions,list) or len(tractions)>64:raise ValueError("Explicit traction list required")
    tri=z[f];av=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])/2;area=np.linalg.norm(av,axis=1)
    selected=set();tags=np.zeros(len(f),dtype=np.int32)
    for j,patch in enumerate(tractions,1):
        if set(patch) not in ({"face_ids","traction_RAS_Pa"},{"face_ids","pressure_Pa"}):raise ValueError("Choose traction vector or inward pressure")
        ids=patch["face_ids"]
        if not isinstance(ids,list) or not ids or any(type(i) is not int or not 0<=i<len(f) for i in ids) or len(set(ids))!=len(ids) or selected.intersection(ids):
            raise ValueError("Invalid or overlapping traction faces")
        selected.update(ids);tags[ids]=j
        if "pressure_Pa" in patch:
            p=patch["pressure_Pa"]
            if not np.isfinite(p) or abs(p)>1e9:raise ValueError("Invalid pressure")
            force=-p*av[ids]/Es
        else:
            v=np.asarray(patch["traction_RAS_Pa"],dtype=float)
            if v.shape!=(3,) or not np.isfinite(v).all() or np.any(np.abs(v)>1e9):raise ValueError("Invalid traction")
            force=area[ids,None]*v/Es
        for k in range(3):np.add.at(rhs,f[ids,k],force/3)
    if nodal_forces_N is not None:
        nf=np.asarray(nodal_forces_N,dtype=float)
        if nf.shape!=(n,3) or not np.isfinite(nf).all() or np.any(np.abs(nf)>1e6):
            raise ValueError("Invalid explicit nodal force field")
        rhs+=nf/(Es*L**2)
    load=rhs.ravel();free=np.setdiff1d(np.arange(3*n),constrained)
    if len(free):u[free]=spsolve(K[free][:,free].tocsc(),load[free]-K[free][:,constrained]@u[constrained])
    residual=K@u-load
    if not np.isfinite(u).all() or not np.isfinite(residual).all():raise ValueError("Nonfinite structural solution")
    if len(free) and np.linalg.norm(residual[free])>1e-8*max(np.linalg.norm(load),np.linalg.norm(K@u),1e-12)+1e-12:raise ValueError("Structural equilibrium failed")
    grad=np.einsum("eia,eib->eab",u.reshape(n,3)[t],G)
    strain=(grad+np.swapaxes(grad,1,2))/2
    trace=np.trace(strain,axis1=1,axis2=2)
    stress=2*mu[:,None,None]*strain+lam[:,None,None]*trace[:,None,None]*np.eye(3)
    dev=stress-np.trace(stress,axis1=1,axis2=2)[:,None,None]*np.eye(3)/3
    vm=np.sqrt(1.5*np.sum(dev*dev,axis=(1,2)))
    density=.5*np.sum(stress*strain,axis=(1,2));energy=float(np.dot(density,vol)*L**3)
    algebraic=.5*float(u@(K@u))*Es*L**3
    if abs(energy-algebraic)>1e-8*max(abs(energy),abs(algebraic),1e-15)+1e-15:raise ValueError("Strain energy assembly mismatch")
    reactions=np.zeros(3*n);reactions[constrained]=residual[constrained]*Es*L**2
    forces=rhs*Es*L**2;reaction=reactions.reshape(n,3);balance=forces+reaction
    moment=np.cross(z*L,balance).sum(axis=0);net=balance.sum(axis=0)
    scale=max(float(np.linalg.norm(forces,axis=1).sum()+np.linalg.norm(reaction,axis=1).sum()),1e-15)
    if np.linalg.norm(net)>1e-7*scale+1e-10 or np.linalg.norm(moment)>1e-7*scale*L+1e-12:raise ValueError("Global force or moment balance failed")
    J=np.linalg.det(np.eye(3)+grad)
    peak=float(np.max(np.linalg.norm(grad,axis=(1,2))))
    fields={"node_displacement_RAS_mm":u.reshape(n,3)*L*1000,"element_infinitesimal_strain":strain,
        "element_linear_stress_Pa":stress,"element_von_mises_Pa":vm,"element_volumetric_strain":trace,
        "element_strain_energy_density_J_m3":density,"element_deformation_determinant":J,
        "node_applied_force_RAS_N":forces,"node_constraint_reaction_RAS_N":reaction,"boundary_load_tags":tags,
        "element_young_modulus_Pa":E,"element_poisson_ratio":nu}
    if not all(np.isfinite(v).all() for v in fields.values()):raise ValueError("Nonfinite solid fields")
    return fields,{"model":"static small-strain isotropic linear elasticity P1 tetrahedral FEM",
       "strain_energy_J":energy,"energy_assembly_residual_J":energy-algebraic,
       "net_force_residual_RAS_N":net.tolist(),"net_moment_residual_RAS_N_m":moment.tolist(),
       "max_displacement_gradient_norm":peak,"minimum_deformation_determinant":float(J.min()),
       "small_strain_review_required":bool(peak>.05 or J.min()<=0),
       "max_free_equilibrium_residual_N":float(np.max(np.abs(residual[free]))*Es*L**2) if len(free) else 0.,
       "limitations":["No large-deformation, viscoelastic or poroelastic constitutive law","P1 displacement elements unsuitable for near-incompressibility; nu limited to 0.45","Explicit material parameters and constraints, not CT-inferred","No physiological calibration or coupled fluid loading"]}
