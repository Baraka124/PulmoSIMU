"""Research discrete flexible centerline mechanics in a sampled lumen field.
Units N, mm, N mm. No torsion, tissue indentation law, or clinical navigation.
"""
import numpy as np
from scipy.optimize import minimize

def sample(field,q,spacing):
    """Trilinear values and exact within-cell physical-axis derivatives."""
    p=q/spacing
    if np.any(p< -1e-9) or np.any(p>np.asarray(field.shape)-1+1e-9):raise ValueError("Instrument sample outside assessed grid")
    p=np.clip(p,0,np.asarray(field.shape)-1)
    k=np.minimum(np.floor(p).astype(int),np.asarray(field.shape)-2);r=p-k
    v=np.zeros(len(q));g=np.zeros_like(q)
    for i in (0,1):
        for j in (0,1):
            for l in (0,1):
                bits=np.array([i,j,l]);w=np.where(bits,r,1-r)
                a=field[tuple((k+bits).T)]
                v+=a*np.prod(w,axis=1)
                for d in range(3):g[:,d]+=a*(2*bits[d]-1)*np.prod(w[:,[e for e in range(3) if e!=d]],axis=1)/spacing[d]
    return v,g

def solve(field,affine,initial_RAS_mm,*,rest_segment_mm,axial_rigidity_N,bending_rigidity_N_mm2,
          radius_mm,contact_stiffness_N_mm,friction_coefficient,sliding_velocity_RAS_mm_s,
          tip_force_RAS_N,max_iterations=300):
    phi=np.asarray(field,dtype=float);a=np.asarray(affine,dtype=float);x=np.asarray(initial_RAS_mm,dtype=float)
    if phi.ndim!=3 or min(phi.shape)<3 or phi.size>2_000_000 or not np.isfinite(phi).all() or not (phi.min()<0<phi.max()):
        raise ValueError("Bounded signed lumen field required")
    if a.shape!=(4,4) or not np.isfinite(a).all() or not np.allclose(a[3],[0,0,0,1]):raise ValueError("Invalid affine")
    spacing=np.linalg.norm(a[:3,:3],axis=0);R=a[:3,:3]/spacing
    if np.any(spacing<.1) or np.any(spacing>10) or not np.allclose(R.T@R,np.eye(3),atol=1e-6,rtol=0):raise ValueError("Orthogonal mm grid required")
    if x.ndim!=2 or x.shape[1]!=3 or not 4<=len(x)<=128 or not np.isfinite(x).all():raise ValueError("Explicit instrument centerline required")
    l,EA,EI,r,k,mu=rest_segment_mm,axial_rigidity_N,bending_rigidity_N_mm2,radius_mm,contact_stiffness_N_mm,friction_coefficient
    if not np.isfinite([l,EA,EI,r,k,mu]).all() or not .1<=l<=5 or not .001<=EA<=1e5 or not 1e-6<=EI<=1e5 or not .05<=r<=10 or not .001<=k<=1e4 or not 0<=mu<=2:
        raise ValueError("Explicit bounded instrument parameters required")
    if type(max_iterations) is not int or not 20<=max_iterations<=1000:raise ValueError("Invalid iteration budget")
    force=np.asarray(tip_force_RAS_N,dtype=float);sliding=np.asarray(sliding_velocity_RAS_mm_s,dtype=float)
    if force.shape!=(3,) or sliding.shape!=(3,) or not np.isfinite(force).all() or not np.isfinite(sliding).all() or np.linalg.norm(force)>100 or np.linalg.norm(sliding)>10000:raise ValueError("Invalid explicit tip load or sliding velocity")
    force=force@R;sliding=sliding@R
    q=(x-a[:3,3])@R;n=len(q)
    upper=(np.asarray(phi.shape)-1)*spacing
    if np.any(q<0) or np.any(q>upper):raise ValueError("Initial instrument outside assessed grid")
    if np.any(np.linalg.norm(np.diff(q,axis=0),axis=1)<.1*l):raise ValueError("Collapsed initial segment")
    if np.linalg.norm(q[1]-q[0])/l<.99 or np.linalg.norm(q[1]-q[0])/l>1.01:raise ValueError("Clamped first segment must match rest length")
    # Sample every segment at a fixed density determined by nominal length.
    subdivisions=int(np.ceil(2*l/min(spacing)))
    if subdivisions>100:raise ValueError("Contact sampling budget exceeded")
    ids=np.repeat(np.arange(n-1),subdivisions);w=np.tile((np.arange(subdivisions)+.5)/subdivisions,n-1)
    def evaluate(z,detail=False):
        p=q.copy();p[2:]=z.reshape(-1,3)
        edge=np.diff(p,axis=0);length=np.linalg.norm(edge,axis=1)
        if np.any(length<1e-10):raise ValueError("Collapsed instrument segment")
        strain=length/l-1
        stretch=.5*EA*l*np.dot(strain,strain);g=np.zeros_like(p)
        d=EA*strain[:,None]*edge/length[:,None];g[:-1]-=d;g[1:]+=d
        bend=np.diff(p,n=2,axis=0);c=EI/l**3
        bending=.5*c*np.sum(bend*bend);g[:-2]+=c*bend;g[1:-1]-=2*c*bend;g[2:]+=c*bend
        points=(1-w[:,None])*p[ids]+w[:,None]*p[ids+1]
        values,grad=sample(phi,points,spacing)
        penetration=np.maximum(values+r,0)
        # Contact stiffness is defined per nominal segment; quadrature distributes it.
        weight=1/subdivisions
        normal_force=k*weight*penetration[:,None]*grad
        contact=.5*k*weight*np.dot(penetration,penetration)
        np.add.at(g,ids,(1-w[:,None])*normal_force);np.add.at(g,ids+1,w[:,None]*normal_force)
        potential=stretch+bending+contact-force@p[-1];g[-1]-=force
        if not detail:return float(potential),g[2:].ravel()
        return p,length,strain,bend,points,values,grad,penetration,normal_force,g,stretch,bending,contact,potential
    initial=q[2:].ravel()
    bounds=[(0,float(v)) for _ in range(n-2) for v in upper]
    result=minimize(evaluate,initial,jac=True,bounds=bounds,method="L-BFGS-B",
        options={"maxiter":max_iterations,"ftol":1e-13,"gtol":1e-8,"maxls":40})
    if not result.success:raise ValueError("Instrument energy minimization did not converge")
    p,length,strain,bend,points,values,grad,penetration,normal_force,g,stretch,bending,contact,potential=evaluate(result.x,True)
    # Reject artificial box reactions and large residuals rather than accepting constrained grid equilibrium.
    residual=float(np.max(np.linalg.norm(g[2:],axis=1)))
    if np.any(p[2:]<1e-7) or np.any(p[2:]>upper-1e-7) or residual>1e-5:
        raise ValueError("Instrument equilibrium or assessed-domain support failed")
    norm=np.linalg.norm(grad,axis=1);normal=grad/np.maximum(norm[:,None],1e-15)
    tangential=sliding-(normal@sliding)[:,None]*normal
    speed=np.linalg.norm(tangential,axis=1)
    friction=-mu*np.linalg.norm(normal_force,axis=1)[:,None]*tangential/np.maximum(speed[:,None],1e-15)
    # Friction is a postprocessed sliding force estimate, not in static equilibrium.
    fields={"centerline_RAS_mm":p@R.T+a[:3,3],"segment_length_mm":length,"segment_axial_strain":strain,
        "discrete_curvature_proxy_per_mm":np.linalg.norm(bend,axis=1)/l**2,
        "contact_samples_RAS_mm":points@R.T+a[:3,3],"sampled_signed_field_mm":values,
        "sampled_penetration_proxy_mm":penetration,"contact_force_on_instrument_RAS_N":-normal_force@R.T,
        "sliding_friction_estimate_RAS_N":friction@R.T,"clamp_reaction_RAS_N":g[:2]@R.T}
    if not all(np.isfinite(v).all() for v in fields.values()):raise ValueError("Nonfinite instrument output")
    return fields,{"model":"discrete extensible bending centerline with sampled penalty contact",
       "iterations":int(result.nit),"axial_energy_N_mm":float(stretch),"bending_energy_N_mm":float(bending),
       "contact_penalty_energy_N_mm":float(contact),"potential_N_mm":float(potential),
       "max_free_equilibrium_residual_N":residual,"maximum_penetration_proxy_mm":float(penetration.max()),
       "maximum_absolute_axial_strain":float(np.max(np.abs(strain))),
       "contact_samples":len(points),"contact_samples_active":int(np.count_nonzero(penetration)),
       "contact_samples_low_gradient":int(np.count_nonzero((penetration>0)&(norm<.25))),
       "sliding_friction_in_equilibrium":False,"limitations":["Sampled voxel-center implicit distance, not exact clearance or continuous collision certification",
         "Quadratic discrete bending, not full Cosserat rod; no torsion or self-contact",
         "Penalty contact against rigid lumen; no tissue compliance or injury model",
         "Friction postprocessed for prescribed sliding only; no stick-slip or insertion dynamics"]}
