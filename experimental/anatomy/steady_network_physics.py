"""Steady linear Newtonian tube network; not 3D CFD or patient-calibrated physiology."""
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve

def solve(edges,pressures_pa,injections_m3_s):
    """Positive injection enters a node; edge flow positive start->end.
    Each connected component must have a pressure reference.
    Every degree-one node must have an explicit pressure or injection (including zero).
    """
    if not isinstance(edges,list) or not 1<=len(edges)<=100000:raise ValueError("Bounded nonempty edge list required")
    if not isinstance(pressures_pa,dict) or not isinstance(injections_m3_s,dict) or not pressures_pa:
        raise ValueError("Explicit pressure and injection maps required")
    ids=set();nodes=set()
    for e in edges:
        i,j,k=e["start"],e["end"],e["id"];r=e["resistance_Pa_s_m3"]
        if any(type(v) is not int or v<0 for v in (i,j,k)) or i==j or k in ids or not np.isfinite(r) or not 1e-3<=r<=1e20:
            raise ValueError("Invalid edge or resistance outside numerical budget")
        ids.add(k);nodes.update((i,j))
    if len(nodes)>100000:raise ValueError("Node budget exceeded")
    if set(pressures_pa)&set(injections_m3_s) or not (set(pressures_pa)|set(injections_m3_s))<=nodes:
        raise ValueError("Boundary nodes unknown or multiply constrained")
    if any(type(k) is not int for k in (*pressures_pa,*injections_m3_s)) or any(not np.isfinite(v) or abs(v)>1e7 for v in pressures_pa.values()) or any(not np.isfinite(v) or abs(v)>1 for v in injections_m3_s.values()):
        raise ValueError("Invalid boundary values or units")
    order=sorted(nodes);idx={v:i for i,v in enumerate(order)}
    i=np.array([idx[e["start"]] for e in edges]);j=np.array([idx[e["end"]] for e in edges])
    g=1/np.array([e["resistance_Pa_s_m3"] for e in edges],dtype=float)
    degree=np.bincount(np.r_[i,j],minlength=len(order))
    terminal=[order[k] for k in np.flatnonzero(degree==1)]
    if any(k not in pressures_pa and k not in injections_m3_s for k in terminal):raise ValueError("Explicit terminal boundary required")
    graph=coo_matrix((np.ones(len(i)),(i,j)),shape=(len(order),len(order))).tocsr()
    nc,labels=connected_components(graph,directed=False)
    known=np.array([idx[k] for k in sorted(pressures_pa)],dtype=int)
    if len(set(labels[known]))!=nc:raise ValueError("Every component requires a pressure reference")
    unknown=np.setdiff1d(np.arange(len(order)),known)
    L=coo_matrix((np.r_[g,g,-g,-g],(np.r_[i,j,i,j],np.r_[i,j,j,i])),shape=graph.shape).tocsr()
    p=np.zeros(len(order));p[known]=[pressures_pa[order[k]] for k in known]
    b=np.zeros(len(order))
    for k,v in injections_m3_s.items():b[idx[k]]=v
    if len(unknown):
        p[unknown]=spsolve(L[unknown][:,unknown],b[unknown]-L[unknown][:,known]@p[known])
    q=g*(p[i]-p[j]);net=np.zeros_like(p)
    np.add.at(net,i,q);np.add.at(net,j,-q)
    if not all(np.isfinite(v).all() for v in (p,q,net)):raise ValueError("Nonfinite network solution")
    residual=float(np.max(np.abs(net[unknown]-b[unknown]))) if len(unknown) else 0.
    scale=max(float(np.max(np.abs(q))),float(np.max(np.abs(b))),1e-15)
    if residual>1e-8*scale+1e-14:raise ValueError("Nodal flow conservation failed")
    dissipation=float(np.sum(q*q/g));power=float(np.dot(p,net))
    if abs(power-dissipation)>1e-8*max(abs(power),dissipation,1e-15)+1e-12:raise ValueError("Power balance failed")
    return {"schema":"pulmo.steady-network/1","nodes":[{"id":k,"pressure_Pa":float(p[n]),"net_injection_m3_s":float(net[n]),
       "boundary":"pressure" if k in pressures_pa else "injection" if k in injections_m3_s else "internal"} for n,k in enumerate(order)],
       "edges":[{"id":e["id"],"start":e["start"],"end":e["end"],"flow_m3_s":float(q[k]),"pressure_drop_Pa":float(p[i[k]]-p[j[k]]),
        "resistance_Pa_s_m3":float(1/g[k]),"dissipation_W":float(q[k]**2/g[k])} for k,e in enumerate(edges)],
       "quality":{"components":int(nc),"max_internal_mass_balance_m3_s":residual,"net_boundary_injection_m3_s":float(net.sum()),
        "boundary_power_W":power,"viscous_dissipation_W":dissipation,"power_balance_residual_W":power-dissipation},
       "model":"steady incompressible linear resistance network","units":"SI","review":"PENDING","clinical_navigation_allowed":False}
