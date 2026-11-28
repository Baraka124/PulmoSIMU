"""Small-domain steady incompressible Stokes FEM, MINI P1+bubble/P1.
Pressure tractions are natural boundary conditions; walls are no-slip.
SI outputs. No convective acceleration or turbulence model.
"""
import numpy as np
from scipy.sparse import coo_matrix,bmat
from scipy.sparse.linalg import spsolve
from fluid_boundary_conditions import prepare
from fluid_surface_fields import evaluate as surface_fields
from mini_convection import assemble as convection

def solve(nodes_mm,tets,boundary,patches,*,viscosity_Pa_s,density_kg_m3,nonlinear=False):
    if not np.isfinite([viscosity_Pa_s,density_kg_m3]).all() or not 1e-6<=viscosity_Pa_s<=1 or not .01<=density_kg_m3<=2000:
        raise ValueError("Explicit physical fluid parameters required")
    x=np.asarray(nodes_mm,dtype=float);t=np.asarray(tets,dtype=np.int64);f=np.asarray(boundary,dtype=np.int64)
    tags,wall,patch_info=prepare(nodes_mm,tets,boundary,patches)
    if type(nonlinear) is not bool or (nonlinear and len(t)>2000):raise ValueError("Nonlinear prototype mesh budget exceeded or invalid mode")
    # Dimensionless system avoids mixed SI scales in the saddle matrix.
    L=float(np.max(np.ptp(x,axis=0)))*1e-3
    ps=max(1.,max(abs(p["pressure_Pa"]) for p in patches))
    us=ps*L/viscosity_Pa_s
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
    rhs=np.zeros((nv,3))
    for r in patch_info:
        sel=tags==r["tag"];traction=-r["pressure_Pa"]/ps*av[sel]/3
        for k in range(3):np.add.at(rhs,f[sel,k],traction)
    fixed=(3*wall[:,None]+np.arange(3)).ravel()
    free=np.setdiff1d(np.arange(3*nv),fixed)
    Af=A[free][:,free];Bf=B[:,free]
    matrix=bmat([[Af,-Bf.T],[-Bf,None]],format="csc")
    load=np.r_[rhs.ravel()[free],np.zeros(n)]
    solution=spsolve(matrix,load)
    if not np.isfinite(solution).all():raise ValueError("Singular or nonfinite Stokes solution")
    convective_work=0.;iterations=0;history=[]
    if nonlinear:
        coefficient=density_kg_m3*us*L/viscosity_Pa_s
        def system(s):
            w=np.zeros(3*nv);w[free]=s[:len(free)]
            C=coefficient*convection(t,G,vol,n,w.reshape(nv,3))
            Cf=C[free][:,free]
            residual=matrix@s-load
            residual[:len(free)]+=Cf@s[:len(free)]
            return C,Cf,residual
        target=1e-9*max(np.linalg.norm(load),1e-12)+1e-12
        for iterations in range(41):
            C,Cf,error=system(solution);err=float(np.linalg.norm(error));history.append(err)
            if err<=target:break
            if iterations==40:raise ValueError("Nonlinear Picard residual did not converge")
            linearized=bmat([[Af+Cf,-Bf.T],[-Bf,None]],format="csc")
            candidate=spsolve(linearized,load)
            if not np.isfinite(candidate).all():raise ValueError("Nonfinite Picard iterate")
            for k in range(10):
                trial=solution+2.**(-k)*(candidate-solution)
                _,_,rr=system(trial)
                if np.linalg.norm(rr)<err:solution=trial;break
            else:raise ValueError("Nonlinear Picard line search failed")
        convective_work=float(solution[:len(free)]@(Cf@solution[:len(free)]))*ps*us*L**2
    else:
        error=matrix@solution-load
    if np.linalg.norm(error)>1e-8*max(np.linalg.norm(load),1e-12)+1e-11:
        raise ValueError("Mixed FEM algebraic residual too high")
    u=np.zeros(3*nv);u[free]=solution[:len(free)];p=solution[len(free):]
    uv=u.reshape(nv,3)
    # Bubble vanishes on exterior faces: flux is exact for discrete trace.
    flux=np.einsum("fa,fa->f",uv[f].mean(axis=1),av)*us*L**2
    patches_out=[]
    for r in patch_info:
        patches_out.append({**r,"outward_flux_m3_s":float(flux[tags==r["tag"]].sum())})
    total=float(flux.sum());scale=max(float(np.abs(flux).sum()),1e-15)
    if abs(total)>1e-8*scale+1e-14:raise ValueError("Global flux conservation failed")
    # P1 part is constant gradient; bubble part has zero element-average gradient.
    grad=np.einsum("eia,eib->eab",uv[t],G)
    div=np.trace(grad,axis1=1,axis2=2)
    ub=uv[n:];div_sq=vol*div**2+np.einsum("ea,eab,eb->e",ub,H,ub)
    div_l2=float(np.sqrt(div_sq.sum()/vol.sum())*us/L)
    diss=float(u@(A@u))*ps*us*L**2
    work=float(u@rhs.ravel())*ps*us*L**2
    if abs(diss+convective_work-work)>1e-7*max(abs(diss),abs(work),abs(convective_work),1e-12)+1e-12:raise ValueError("Discrete fluid power balance failed")
    # Center value includes bubble=1; center gradient bubble=0.
    cell_velocity=(uv[t].mean(axis=1)+ub)*us
    grad_si=grad*us/L
    curl=np.stack([grad_si[:,2,1]-grad_si[:,1,2],grad_si[:,0,2]-grad_si[:,2,0],grad_si[:,1,0]-grad_si[:,0,1]],axis=1)
    speed=float(np.max(np.linalg.norm(cell_velocity,axis=1)))
    re=density_kg_m3*speed*L/viscosity_Pa_s
    quality={"nodes":n,"tetrahedra":nt,"velocity_dofs":3*nv,"pressure_dofs":n,
       "relative_algebraic_residual":float(np.linalg.norm(error)/max(np.linalg.norm(load),1e-12)),
       "global_outward_flux_residual_m3_s":total,"wall_flux_m3_s":float(flux[tags==0].sum()),
       "divergence_rms_per_s":div_l2,"viscous_dissipation_W":diss,"traction_power_W":work,
       "power_residual_W":work-diss-convective_work,"discrete_advective_power_W":convective_work,
       "flow_model":"steady_advective_navier_stokes" if nonlinear else "steady_stokes",
       "nonlinear_iterations":iterations,"nonlinear_residual_history":history,"domain_length_Reynolds_screening":float(re),
       "creeping_flow_assumption_review_required":bool(re>1) if not nonlinear else None,"patches":patches_out,
       "limitations":["Weak incompressibility, not pointwise divergence free","No convection, transient terms or wall motion",
         "Pressure traction does not enforce pointwise pressure values","Voxel-cell boundary is not surface fitted"]}
    if nonlinear:
        quality["limitations"]=["Steady laminar advective form; no turbulence, transient terms or wall motion","Weak incompressibility; discrete advective power is not certified boundary kinetic-energy flux","No backflow stabilization; high Reynolds flows may fail or be underresolved","Pressure traction does not enforce pointwise pressure","Voxel-cell boundary is not surface fitted"]
    arrays={"node_velocity_RAS_m_s":uv[:n]*us,"node_pressure_Pa":p*ps,
       "element_bubble_velocity_RAS_m_s":ub*us,"element_center_velocity_RAS_m_s":cell_velocity,
       "element_center_velocity_gradient_per_s":grad_si,"element_center_vorticity_per_s":curl,
       "boundary_tags":tags,"boundary_outward_flux_m3_s":flux}
    surface,surface_report=surface_fields(x,t,f,arrays["node_velocity_RAS_m_s"],arrays["node_pressure_Pa"],arrays["element_bubble_velocity_RAS_m_s"],tags,viscosity_Pa_s=viscosity_Pa_s)
    arrays.update(surface);quality["surface_stress"]=surface_report
    if not all(np.isfinite(v).all() for v in arrays.values()):raise ValueError("Nonfinite output fields")
    return arrays,quality
