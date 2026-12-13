"""Conservative bounded surface screening; no clinical or print certification."""
import numpy as np

def intersection_screen(p,f,*,pair_cap=20000,face_cap=12000):
    """Test nonincident triangle pairs using separating axes, including coplanar axes.
    Shared vertices are excluded; touching within tolerance is a candidate, not proof.
    A truncated screen never certifies absence of intersections.
    """
    p=np.asarray(p,dtype=float);f=np.asarray(f)
    if p.ndim!=2 or p.shape[1]!=3 or f.ndim!=2 or f.shape[1]!=3 or not len(f) or not np.isfinite(p).all():
        raise ValueError("Invalid surface")
    if not np.issubdtype(f.dtype,np.integer) or f.min()<0 or f.max()>=len(p):raise ValueError("Invalid index")
    if pair_cap<1 or face_cap<1:raise ValueError("Invalid limits")
    if len(f)>face_cap:
        return {"state":"NOT_ASSESSED","reason":"FACE_CAP","faces":len(f),"candidate_pairs":0,"complete":False}
    t=p[f]; lo=t.min(axis=1);hi=t.max(axis=1)
    eps=max(1e-9,float(np.ptp(p,axis=0).max())*1e-9)
    axis=int(np.argmax(np.ptp(p,axis=0)));order=np.argsort(lo[:,axis],kind="stable")
    active=[];tested=0;hits=[]; examined=0
    def result(complete):
        return {"state":"CANDIDATES_FOUND" if hits else ("NO_NONINCIDENT_CANDIDATES" if complete else "PARTIAL"),
                "complete":complete,"candidate_pairs":len(hits),"examples":hits[:20],
                "examined_pairs":examined,"tested_pairs":tested,"shared_vertex_pairs_excluded":True,
                "certifies_no_self_intersections":False}
    for i in order:
        active=[j for j in active if hi[j,axis]+eps>=lo[i,axis]]
        for j in active:
            if examined>=pair_cap:return result(False)
            examined+=1
            if np.any(hi[j]+eps<lo[i]) or np.any(hi[i]+eps<lo[j]) or np.intersect1d(f[i],f[j]).size:continue
            tested+=1
            a,b=t[i]-t[i,0],t[j]-t[i,0]
            ea=np.roll(a,-1,axis=0)-a;eb=np.roll(b,-1,axis=0)-b
            na=np.cross(ea[0],ea[1]);nb=np.cross(eb[0],eb[1])
            axes=np.vstack([na,nb,np.cross(ea[:,None,:],eb[None,:,:]).reshape(-1,3),
                            np.cross(na,ea),np.cross(nb,eb)])
            lengths=np.linalg.norm(axes,axis=1);axes=axes[lengths>1e-15]/lengths[lengths>1e-15,None]
            x=a@axes.T;y=b@axes.T
            if not np.any((x.max(axis=0)+eps<y.min(axis=0))|(y.max(axis=0)+eps<x.min(axis=0))):
                hits.append([int(i),int(j)])
        active.append(i)
    return result(True)

def completeness(report,native_layers,display_layers):
    """Record actual exported layer availability; never infer anatomical correctness."""
    native={n for n,_,_ in native_layers};display={n for n,_,_ in display_layers}
    expected=("airway","artery","vein","LUL","LLL","RUL","RML","RLL")
    rows={}
    for n in expected:
        q=report.get(n,{})
        rows[n]={"source_voxels":q.get("source_voxels"),"native_exported":n in native,
                 "display_exported":n in display,"block_reason":q.get("reason"),
                 "source_state":q.get("source_state","NOT_RECORDED")}
    return {"layers":rows,"native_exported_count":sum(n in native for n in expected),
            "display_exported_count":sum(n in display for n in expected),
            "expected_count":len(expected),"anatomical_completeness_validated":False}
