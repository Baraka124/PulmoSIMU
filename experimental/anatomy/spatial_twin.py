"""Research graph-resolved steady flow; explicit terminal coupling, never inferred vascular connectivity."""
import json, math
from pathlib import Path
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import spsolve
from regional_twin import sha, exact, number

NAMES=("airway","artery","vein")
SCHEMA="pulmo.spatial-twin-experiment/1"
MAX_NODES=300000
MAX_EDGES=900000
MAX_PAIRS=4096

def graph(net):
    xyz=np.asarray(net["nodes_ras_mm"],dtype=float)
    radii=np.asarray(net["radii_mm"],dtype=float)
    edges=np.asarray(net["edges"],dtype=int)
    n=len(xyz)
    if not 2<=n<=100000 or xyz.shape!=(n,3) or radii.shape!=(n,) or not np.isfinite(xyz).all() or not np.isfinite(radii).all() or np.any(radii<=0):raise ValueError("Invalid graph geometry")
    if edges.ndim!=2 or edges.shape[1]!=2 or not 1<=len(edges)<=300000 or np.any(edges<0) or np.any(edges>=n):raise ValueError("Invalid edges")
    length=np.linalg.norm(xyz[edges[:,0]]-xyz[edges[:,1]],axis=1)*.001
    if np.any(length<=0):raise ValueError("Zero length")
    degrees=np.bincount(edges.ravel(),minlength=n)
    if np.any(degrees!=np.asarray(net["degrees"])):raise ValueError("Degree mismatch")
    seam=np.asarray(net["seam_nodes"],dtype=bool)
    lobes=np.asarray(net["node_lobes"],dtype=int)
    if seam.shape!=(n,) or lobes.shape!=(n,):raise ValueError("Invalid graph metadata")
    # trapezoidal integration of inverse fourth power along each measured skeleton edge
    radius=radii*.001
    geom=8/math.pi*length*(radius[edges[:,0]]**-4+radius[edges[:,1]]**-4)/2
    return xyz,edges,geom,degrees,seam,lobes

def node(value,g,terminal=True):
    if type(value) is not int or not 0<=value<len(g[0]) or (terminal and (g[3][value]!=1 or g[4][value])):raise ValueError("Explicit non-seam terminal required")
    return value

def solve(n,edges,resistance,boundary):
    edges=np.asarray(edges,dtype=int);r=np.asarray(resistance,dtype=float)
    if np.any(~np.isfinite(r)) or np.any(r<=0):raise ValueError("Invalid resistance")
    u,v=edges.T;g=1/r
    # scale network conductance for sparse numerical conditioning
    scale=float(g.max());w=g/scale
    L=coo_matrix((np.r_[w,w,-w,-w],(np.r_[u,v,u,v],np.r_[u,v,v,u])),shape=(n,n)).tocsr()
    _,comp=connected_components(L,directed=False)
    fixed=np.array(sorted(boundary),dtype=int)
    if not len(fixed):raise ValueError("Boundary required")
    active=np.isin(comp,comp[fixed]);free=np.flatnonzero(active & ~np.isin(np.arange(n),fixed))
    p=np.full(n,np.nan);p[fixed]=[boundary[i] for i in fixed]
    if len(free):p[free]=spsolve(L[free][:,free],-L[free][:,fixed]@p[fixed])
    if not np.isfinite(p[active]).all():raise ValueError("Singular network")
    q=(p[u]-p[v])*g
    net=np.bincount(u,weights=np.nan_to_num(q),minlength=n)-np.bincount(v,weights=np.nan_to_num(q),minlength=n)
    tol=max(1e-14,float(np.max(np.abs(net[fixed])))*1e-7)
    residual=float(np.max(np.abs(net[free]))) if len(free) else 0.
    if residual>tol or abs(float(sum(net[fixed])))>tol*len(fixed):raise ValueError("Mass balance failed")
    return p,q,net,active,residual

def clean(x):
    return [float(v) if np.isfinite(v) else None for v in x]

def run(parent,out,p):
    exact(p,("operator_parameters_attested","parameter_source","air_viscosity_Pa_s","blood_viscosity_Pa_s","airway_inlet_pressure_Pa","alveolar_pressure_Pa","arterial_pressure_Pa","venous_pressure_Pa","roots","terminal_pairs","scenarios"))
    if p["operator_parameters_attested"] is not True or p["parameter_source"] not in ("ASSUMED_RESEARCH","OPERATOR_REPORTED"):raise ValueError("Provenance required")
    for k in ("air_viscosity_Pa_s","blood_viscosity_Pa_s"):number(p[k],1e-7,.1)
    for k in ("airway_inlet_pressure_Pa","alveolar_pressure_Pa","arterial_pressure_Pa","venous_pressure_Pa"):number(p[k],-1e5,1e5)
    if p["airway_inlet_pressure_Pa"]<=p["alveolar_pressure_Pa"] or p["arterial_pressure_Pa"]<=p["venous_pressure_Pa"]:raise ValueError("Positive pressure gradient required")
    source=parent/"network-graph.json";identity=sha(source);atlas=json.loads(source.read_text())
    if atlas["schema"]!="pulmo.atlas-networks/1":raise ValueError("Atlas graph required")
    territory_path=parent/"territories.json";territory_sha=sha(territory_path);territory=json.loads(territory_path.read_text())
    if territory.get("schema")!="pulmo.atlas-territories/1" or territory.get("ct_sha256")!=atlas["ct_sha256"]:raise ValueError("Territory lineage mismatch")
    seeds={x["airway_node_id"]:x["id"] for x in territory["territories"].get("seeds",[])}
    graphs={k:graph(atlas["networks"][k]) for k in NAMES}
    exact(p["roots"],NAMES)
    roots={k:node(p["roots"][k],graphs[k],False) for k in NAMES}
    for k in NAMES:
        if graphs[k][4][roots[k]]:raise ValueError("Seam root excluded")
    pairs=p["terminal_pairs"]
    if not isinstance(pairs,list) or not 1<=len(pairs)<=MAX_PAIRS:raise ValueError("Explicit terminal coupling required")
    used={k:{roots[k]} for k in NAMES}
    for pair in pairs:
        exact(pair,(*NAMES,"microvascular_resistance_Pa_s_m3","fresh_fraction"))
        for k in NAMES:
            i=node(pair[k],graphs[k])
            if i in used[k]:raise ValueError("Duplicate terminal")
            used[k].add(i)
        labels=[graphs[k][5][pair[k]] for k in NAMES]
        if labels[0]==0 or len(set(labels))!=1:raise ValueError("Same-lobe terminal pairs required")
        number(pair["fresh_fraction"],0,1);number(pair["microvascular_resistance_Pa_s_m3"],1e3,1e15)
    scenarios=p["scenarios"]
    if not isinstance(scenarios,list) or len(scenarios)>6:raise ValueError("Scenario budget")
    labels=set()
    for s in scenarios:
        exact(s,("name","network","edge_ids","radius_factor"))
        if not isinstance(s["name"],str) or not 1<=len(s["name"])<=60 or s["name"] in labels or s["name"]=="baseline" or s["network"] not in NAMES:raise ValueError("Scenario identity")
        labels.add(s["name"]);number(s["radius_factor"],.05,2)
        ids=s["edge_ids"]
        if not isinstance(ids,list) or not ids or len(ids)>10000 or any(type(i)is not int or not 0<=i<len(graphs[s["network"]][1]) for i in ids) or len(set(ids))!=len(ids):raise ValueError("Invalid edge selection")
    # Ensure every selected terminal is connected to its own root through source edges, never through an artificial microvascular bridge.
    for k,g in graphs.items():
        u,v=g[1].T;n=len(g[0]);adj=coo_matrix((np.ones(len(u)*2),(np.r_[u,v],np.r_[v,u])),shape=(n,n)).tocsr()
        _,c=connected_components(adj,directed=False)
        if any(c[i]!=c[roots[k]] for i in used[k]):raise ValueError("Selected terminal disconnected from source root")
    na=len(graphs["artery"][0]);nv=len(graphs["vein"][0]);ea=len(graphs["artery"][1])
    ve=np.vstack((graphs["artery"][1],graphs["vein"][1]+na,np.array([[x["artery"],x["vein"]+na] for x in pairs])))
    def compute(s=None):
        resist={k:g[2]*(p["air_viscosity_Pa_s"] if k=="airway" else p["blood_viscosity_Pa_s"]) for k,g in graphs.items()}
        if s:resist[s["network"]][s["edge_ids"]]/=s["radius_factor"]**4
        ab={roots["airway"]:p["airway_inlet_pressure_Pa"],**{x["airway"]:p["alveolar_pressure_Pa"] for x in pairs}}
        ap,aq,an,aa,ar=solve(len(graphs["airway"][0]),graphs["airway"][1],resist["airway"],ab)
        vp,vq,vn,va,vr=solve(na+nv,ve,np.r_[resist["artery"],resist["vein"],[x["microvascular_resistance_Pa_s_m3"] for x in pairs]],{roots["artery"]:p["arterial_pressure_Pa"],roots["vein"]+na:p["venous_pressure_Pa"]})
        terminals=[]
        for i,x in enumerate(pairs):
            air=-an[x["airway"]];blood=vq[-len(pairs)+i];fresh=air*x["fresh_fraction"]
            if air< -1e-14 or blood< -1e-14:raise ValueError("Reverse terminal flow")
            terminals.append({"pair_id":i,"territory_id":seeds.get(x["airway"]),"nodes":{k:x[k] for k in NAMES},"lobe_label":int(graphs["airway"][5][x["airway"]]),"ras_mm":graphs["airway"][0][x["airway"]].tolist(),"fresh_L_min":float(fresh*60000),"blood_L_min":float(blood*60000),"V_Q":float(fresh/blood) if blood>1e-14 else None})
        lobes={}
        for l in range(1,6):
            ts=[t for t in terminals if t["lobe_label"]==l];fresh=math.fsum(t["fresh_L_min"] for t in ts);blood=math.fsum(t["blood_L_min"] for t in ts)
            lobes[str(l)]={"paired_terminals":len(ts),"fresh_L_min":fresh if ts else None,"blood_L_min":blood if ts else None,"V_Q":fresh/blood if blood>1e-12 else None}
        return {"lobes":lobes,"terminals":terminals,"pressure_Pa":{"airway":clean(ap),"artery":clean(vp[:na]),"vein":clean(vp[na:])},"edge_flow_m3_s":{"airway":clean(aq),"artery":clean(vq[:ea]),"vein":clean(vq[ea:-len(pairs)])},"residual_m3_s":{"airway":ar,"vascular":vr},"unresolved_nodes":{"airway":int((~aa).sum()),"artery":int((~va[:na]).sum()),"vein":int((~va[na:]).sum())}}
    baseline=compute();results=[]
    for s in scenarios:
        r=compute(s)
        r["delta_terminals"]=[{"pair_id":x["pair_id"],"fresh_L_min":x["fresh_L_min"]-y["fresh_L_min"],"blood_L_min":x["blood_L_min"]-y["blood_L_min"]} for x,y in zip(r["terminals"],baseline["terminals"])]
        results.append({"scenario":s,**r})
    if sha(source)!=identity or sha(territory_path)!=territory_sha:raise ValueError("Graph changed")
    out.mkdir()
    def write(name,obj):
        f=out/name;f.write_text(json.dumps(obj,allow_nan=False,separators=(",",":"))+"\n");return {"sha256":sha(f),"bytes":f.stat().st_size}
    assets={"experiment.json":write("experiment.json",p)}
    report={"schema":SCHEMA,"graph_sha256":identity,"territories_sha256":territory_sha,"territory_mapping":"Lookup by airway terminal seed ID; unpaired territories unresolved","ct_sha256":atlas["ct_sha256"],"review":"PENDING","clinical_navigation_allowed":False,"baseline":baseline,"scenarios":results,"assets":assets,"limitations":["Steady laminar rigid-tube model, EDT radius is geometric proxy","Operator-defined microvascular bridges, not observed anatomy","Unselected terminal boundaries sealed by assumption; disconnected components unresolved","No gas exchange, compliance, pulsatility, autoregulation or patient calibration"]}
    write("spatial-twin-experiment.json",report)
    return report
