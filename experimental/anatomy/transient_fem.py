"""Small-domain transient incompressible Stokes/Navier-Stokes FEM, initially at rest."""
import numpy as np
from scipy.sparse import bmat
from scipy.sparse.linalg import spsolve
from fluid_boundary_conditions import prepare
from fluid_surface_fields import evaluate
from mini_transient_assembly import assemble
from mini_convection import assemble as convection

def solve(nodes_mm,tets,boundary,patches,times_s,pressure_waveforms,*,viscosity_Pa_s,density_kg_m3,nonlinear=False):
    if type(nonlinear) is not bool or not np.isfinite([viscosity_Pa_s,density_kg_m3]).all() or not 1e-6<=viscosity_Pa_s<=1 or not .01<=density_kg_m3<=2000:
        raise ValueError("Explicit physical parameters required")
    time=np.asarray(times_s,dtype=float)
    if time.ndim!=1 or not 2<=len(time)<=201 or not np.isfinite(time).all() or time[0]!=0 or np.any(np.diff(time)<1e-5) or time[-1]>60:
        raise ValueError("Bounded increasing time grid from zero required")
    tags,wall,info=prepare(nodes_mm,tets,boundary,patches)
    x=np.asarray(nodes_mm,dtype=float);t=np.asarray(tets,dtype=np.int64);f=np.asarray(boundary,dtype=np.int64)
    n=len(x);nt=len(t);nv=n+nt
    if nt>2000 or len(time)*(4*n+3*nt+2*len(f))>2_000_000:
        raise ValueError("Transient mesh or output budget exceeded")
    if not isinstance(pressure_waveforms,dict) or set(pressure_waveforms)!={r["name"] for r in info}:
        raise ValueError("Waveform required for every patch")
    waves=np.array([pressure_waveforms[r["name"]] for r in info],dtype=float)
    if waves.shape!=(len(info),len(time)) or not np.isfinite(waves).all() or np.any(np.abs(waves)>1e6):
        raise ValueError("Invalid sampled pressure waveforms")
    if not np.allclose(waves[:,0],waves[0,0],rtol=0,atol=1e-10) or any(abs(r["pressure_Pa"]-waves[k,0])>1e-10 for k,r in enumerate(info)):
        raise ValueError("Initial rest requires equal initial patch pressures")
    L=float(np.max(np.ptp(x,axis=0)))*1e-3;ps=max(1.,float(np.abs(waves).max()));us=ps*L/viscosity_Pa_s
    A,B,M,G,H,vol,av=assemble(x,t,f,L)
    fixed=(3*wall[:,None]+np.arange(3)).ravel();free=np.setdiff1d(np.arange(3*nv),fixed)
    Af=A[free][:,free];Bf=B[:,free];Mf=M[free][:,free]
    tau=density_kg_m3*L**2/viscosity_Pa_s
    coeff=density_kg_m3*us*L/viscosity_Pa_s
    power_scale=ps*us*L**2;energy_scale=density_kg_m3*us**2*L**3
    # Unit normal pressure traction loads for each fixed patch.
    loads=[]
    for r in info:
        rhs=np.zeros((nv,3));sel=tags==r["tag"]
        for j in range(3):np.add.at(rhs,f[sel,j],-av[sel]/3)
        loads.append(rhs.ravel()[free])
    loads=np.array(loads)
    solution=np.r_[np.zeros(len(free)),np.full(n,waves[0,0]/ps)]
    U=[];P=[];UB=[];Q=[];WSS=[];records=[]
    for k,now in enumerate(time):
        prev=solution[:len(free)].copy()
        force=waves[:,k]@loads/ps
        it=0;conv_power=0.;residual=0.;kinetic_change=0.;numerical_loss=0.;energy_error=0.
        if k:
            dt=float(now-time[k-1]);K=Af+(tau/dt)*Mf
            matrix=bmat([[K,-Bf.T],[-Bf,None]],format="csc")
            rhs=np.r_[force+(tau/dt)*(Mf@prev),np.zeros(n)]
            solution=spsolve(matrix,rhs)
            if not np.isfinite(solution).all():raise ValueError("Nonfinite transient linear solution")
            if nonlinear:
                def evaluate_iter(s):
                    w=np.zeros(3*nv);w[free]=s[:len(free)]
                    C=(coeff*convection(t,G,vol,n,w.reshape(nv,3)))[free][:,free]
                    res=matrix@s-rhs;res[:len(free)]+=C@s[:len(free)]
                    return C,res
                target=1e-9*max(np.linalg.norm(rhs),1e-12)+1e-12
                for it in range(41):
                    C,res=evaluate_iter(solution);err=float(np.linalg.norm(res))
                    if err<=target:break
                    if it==40:raise ValueError("Transient nonlinear iteration did not converge")
                    candidate=spsolve(bmat([[K+C,-Bf.T],[-Bf,None]],format="csc"),rhs)
                    if not np.isfinite(candidate).all():raise ValueError("Nonfinite nonlinear iterate")
                    for back in range(10):
                        trial=solution+2.**(-back)*(candidate-solution)
                        _,rr=evaluate_iter(trial)
                        if np.linalg.norm(rr)<err:solution=trial;break
                    else:raise ValueError("Transient nonlinear line search failed")
                conv_power=float(solution[:len(free)]@(C@solution[:len(free)]))*power_scale
            else:res=matrix@solution-rhs
            residual=float(np.linalg.norm(res)/max(np.linalg.norm(rhs),1e-12))
            if np.linalg.norm(res)>1e-8*max(np.linalg.norm(rhs),1e-12)+1e-11:raise ValueError("Transient FEM residual too high")
        w=solution[:len(free)];p=solution[len(free):]*ps
        u=np.zeros(3*nv);u[free]=w;uv=u.reshape(nv,3)*us
        flux=np.einsum("fa,fa->f",uv[f].mean(axis=1),av)*L**2
        if abs(flux.sum())>1e-8*max(float(np.abs(flux).sum()),1e-15)+1e-14:raise ValueError("Transient flux conservation failed")
        energy=.5*float(w@(Mf@w))*energy_scale
        diss=float(w@(Af@w))*power_scale
        work=float(w@force)*power_scale
        if k:
            kinetic_change=energy-.5*float(prev@(Mf@prev))*energy_scale
            dw=w-prev;numerical_loss=.5*float(dw@(Mf@dw))*energy_scale
            energy_error=dt*(work-diss-conv_power)-kinetic_change-numerical_loss
            if abs(energy_error)>1e-7*max(abs(dt*work),abs(dt*diss),abs(dt*conv_power),abs(kinetic_change),numerical_loss,1e-12)+1e-12:
                raise ValueError("Transient discrete energy balance failed")
        surface,_=evaluate(x,t,f,uv[:n],p,uv[n:],tags,viscosity_Pa_s=viscosity_Pa_s)
        U.append(uv[:n]);UB.append(uv[n:]);P.append(p);Q.append(flux);WSS.append(surface["wall_shear_magnitude_Pa"])
        records.append({"time_s":float(now),"kinetic_energy_J":energy,"kinetic_energy_change_J":kinetic_change,
          "backward_euler_numerical_dissipation_J":numerical_loss,"traction_power_W":work,
          "viscous_dissipation_W":diss,"discrete_advective_power_W":conv_power,
          "step_energy_residual_J":energy_error,"relative_algebraic_residual":residual,
          "global_outward_flux_residual_m3_s":float(flux.sum()),"nonlinear_iterations":it,
          "patch_flux_m3_s":{r["name"]:float(flux[tags==r["tag"]].sum()) for r in info}})
    fields={"times_s":time,"node_velocity_RAS_m_s":np.array(U),"node_pressure_Pa":np.array(P),
        "element_bubble_velocity_RAS_m_s":np.array(UB),"boundary_outward_flux_m3_s":np.array(Q),
        "wall_shear_magnitude_Pa":np.array(WSS),"boundary_tags":tags}
    if not all(np.isfinite(v).all() for v in fields.values()):raise ValueError("Nonfinite transient fields")
    return fields,{"model":"transient_navier_stokes" if nonlinear else "transient_stokes",
       "initial_state":"rest with uniform pressure","time_scheme":"backward Euler; converged Picard if nonlinear",
       "samples":records,"max_step_energy_residual_J":max(abs(r["step_energy_residual_J"]) for r in records),
       "max_global_flux_residual_m3_s":max(abs(r["global_outward_flux_residual_m3_s"]) for r in records),
       "limitations":["Fixed geometry; weak incompressibility","No turbulence or backflow stabilization",
           "No temporal or spatial convergence certification","Discrete advective power is not certified kinetic-energy boundary flux"]}
