"""Research lumped network, SI units. Rigid resistive edges and linear node compliance.
Pressure relative to fixed external pressure; no inertance or moving-wall coupling.
"""
import numpy as np
from scipy.sparse import coo_matrix,diags
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

def simulate(edges,times_s,pressure_waveforms,compliances,initial_pressures,*,quadratic_losses=None,injection_waveforms=None):
    t=np.asarray(times_s,dtype=float)
    if t.ndim!=1 or not 2<=len(t)<=10001 or not np.isfinite(t).all() or t[0]!=0 or np.any(np.diff(t)<1e-5) or t[-1]>300:
        raise ValueError("Explicit increasing time grid from zero required")
    if not isinstance(edges,list) or not 1<=len(edges)<=10000:raise ValueError("Bounded nonempty network required")
    ids=set();nodes=set()
    for e in edges:
        i,j,k=e["start"],e["end"],e["id"];r=e["resistance_Pa_s_m3"]
        if any(type(v) is not int or v<0 for v in (i,j,k)) or i==j or k in ids or not np.isfinite(r) or not 1e-3<=r<=1e20:
            raise ValueError("Invalid edge")
        ids.add(k);nodes.update((i,j))
    losses={} if quadratic_losses is None else quadratic_losses
    injections={} if injection_waveforms is None else injection_waveforms
    if not all(isinstance(v,dict) for v in (pressure_waveforms,compliances,initial_pressures,losses,injections)) or not pressure_waveforms:
        raise ValueError("Explicit pressure, compliance and initial conditions required")
    if not set(losses)<=ids or not (set(pressure_waveforms)|set(injections)|set(compliances))<=nodes or set(initial_pressures)!=set(compliances):
        raise ValueError("Unknown node/edge or incomplete initial conditions")
    if set(pressure_waveforms)&(set(compliances)|set(injections)):
        raise ValueError("Pressure nodes cannot store volume or prescribe injection")
    if any(type(k) is not int for d in (pressure_waveforms,compliances,initial_pressures,losses,injections) for k in d):
        raise ValueError("Integer identifiers required")
    if any(not np.isfinite(c) or not 1e-15<=c<=.01 for c in compliances.values()) or any(not np.isfinite(k) or not 0<=k<=1e24 for k in losses.values()):
        raise ValueError("Invalid compliance or quadratic loss coefficient")
    if any(not np.isfinite(p) or abs(p)>1e7 for p in initial_pressures.values()):
        raise ValueError("Invalid initial pressure")
    order=sorted(nodes);idx={k:i for i,k in enumerate(order)}
    n=len(order);m=len(edges)
    if len(t)*(n+m)>2_000_000:raise ValueError("Transient output budget exceeded")
    i=np.array([idx[e["start"]] for e in edges]);j=np.array([idx[e["end"]] for e in edges])
    R=np.array([e["resistance_Pa_s_m3"] for e in edges],dtype=float)
    K=np.array([losses.get(e["id"],0.) for e in edges],dtype=float)
    incidence=coo_matrix((np.r_[np.ones(m),-np.ones(m)],(np.r_[i,j],np.tile(np.arange(m),2))),shape=(n,m)).tocsr()
    degree=np.bincount(np.r_[i,j],minlength=n)
    if any(order[k] not in pressure_waveforms and order[k] not in compliances and order[k] not in injections for k in np.flatnonzero(degree==1)):
        raise ValueError("Explicit terminal boundary or compliance required")
    graph=coo_matrix((np.ones(m),(i,j)),shape=(n,n)).tocsr()
    nc,labels=connected_components(graph,directed=False)
    known=np.array([idx[k] for k in sorted(pressure_waveforms)],dtype=int)
    if len(set(labels[known]))!=nc:raise ValueError("Pressure reference required in each component")
    unknown=np.setdiff1d(np.arange(n),known)
    C=np.zeros(n)
    for k,v in compliances.items():C[idx[k]]=v
    def wave(mapping,bound):
        out=np.zeros((len(t),n))
        for k,v in mapping.items():
            a=np.asarray(v,dtype=float)
            if a.shape!=t.shape or not np.isfinite(a).all() or np.any(np.abs(a)>bound):raise ValueError("Invalid sampled waveform")
            out[:,idx[k]]=a
        return out
    prescribed=wave(pressure_waveforms,1e7);injected=wave(injections,1.)
    P=np.zeros((len(t),n));Q=np.zeros((len(t),m));external=np.zeros_like(P)
    p=np.full(n,float(np.mean(prescribed[0,known])));p[known]=prescribed[0,known]
    stored=np.array([idx[k] for k in sorted(compliances)],dtype=int)
    for k,v in initial_pressures.items():p[idx[k]]=v
    def flow(p):
        dp=p[i]-p[j]
        # Stable positive quadratic root: |dp|=R|q|+K|q|^2.
        q=2*dp/(R+np.sqrt(R*R+4*K*np.abs(dp)))
        g=1/(R+2*K*np.abs(q))
        return q,g
    max_residual=0.;max_energy_residual=0.;work=0.;heat=0.;numerical_loss=0.;max_iter=0
    for k in range(len(t)):
        old=p.copy()
        p[known]=prescribed[k,known]
        # At t=0 solve only algebraic nodes, with storage pressures fixed.
        free=np.setdiff1d(unknown,stored) if k==0 else unknown
        dt=t[k]-t[k-1] if k else 1.
        storage=C/dt if k else np.zeros(n)
        def residual(p):
            q,g=flow(p);net=incidence@q
            return net+storage*(p-old)-injected[k],q,g
        for it in range(60):
            res,q,g=residual(p)
            err=float(np.max(np.abs(res[free]))) if len(free) else 0.
            scale=max(float(np.max(np.abs(q))),float(np.max(np.abs(injected[k]))),float(np.max(np.abs(storage*(p-old)))),1e-15)
            if err<=1e-10*scale+1e-14:break
            jac=incidence@diags(g)@incidence.T+diags(storage)
            delta=spsolve(jac[free][:,free].tocsc(),-res[free])
            if not np.isfinite(delta).all():raise ValueError("Nonfinite Newton correction")
            for back in range(25):
                candidate=p.copy();candidate[free]+=delta*2.**(-back)
                rr,_,_=residual(candidate)
                if np.max(np.abs(rr[free]))<err:p=candidate;break
            else:raise ValueError("Nonlinear network line search failed")
        else:raise ValueError("Nonlinear network did not converge")
        if not np.isfinite(p).all() or not np.isfinite(q).all():raise ValueError("Nonfinite transient solution")
        max_iter=max(max_iter,it);max_residual=max(max_residual,err)
        P[k]=p;Q[k]=q
        net=incidence@q
        external[k]=injected[k];external[k,known]=net[known]
        if k:
            diss=float(np.sum(R*q*q+K*np.abs(q)**3))*dt
            energy=float(np.sum(.5*C*(p*p-old*old)))
            numerical=float(np.sum(.5*C*(p-old)**2))
            w=float(np.dot(p,external[k]))*dt
            balance=w-diss-energy-numerical
            if abs(balance)>1e-8*max(abs(w),abs(diss),abs(energy),numerical,1e-12)+1e-10:
                raise ValueError("Discrete energy balance failed")
            max_energy_residual=max(max_energy_residual,abs(balance));work+=w;heat+=diss;numerical_loss+=numerical
    V=P*C
    return {"times_s":t,"node_ids":np.asarray(order,dtype=np.int64),"edge_ids":np.asarray([e["id"] for e in edges],dtype=np.int64),
        "pressure_Pa":P,"flow_m3_s":Q,"compliant_volume_m3":V,"external_injection_m3_s":external,
        "quality":{"max_nodal_residual_m3_s":max_residual,"max_step_energy_residual_J":max_energy_residual,
          "external_work_J":work,"viscous_and_quadratic_loss_J":heat,"backward_euler_numerical_dissipation_J":numerical_loss,
          "elastic_energy_change_J":float(np.sum(.5*C*(P[-1]**2-P[0]**2))),"max_newton_iterations":max_iter,
          "connected_components":int(nc),"initial_external_injection_excludes_storage_derivative":True}}
