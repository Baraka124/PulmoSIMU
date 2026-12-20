"""AR.09–10: source-linked airway/artery/vein kinematic evidence.
No fluid/solid solve, pressure-flow or patient calibration. Inter-lobe and seam
edges are excluded from metrics; surfaces use the global common map separately.
"""
import json
from pathlib import Path
import numpy as np
from regional_twin import LOBES, sha

PROFILE="AR09-10/1"
NAMES=("airway","artery","vein")
GRAPH_REL="atlas/network-graph.json"
MAX_GRAPH_BYTES=64*1024**2
MAX_NODES=100_000
MAX_EDGES=300_000
MAX_EDGES_PER_LOBE=2048
METRICS=("length_ratio","effective_area_ratio","rms_midpoint_displacement_mm","max_sample_midpoint_displacement_mm")

def _integers(v,n,cols=None):
    a=np.asarray(v)
    shape=(n,cols) if cols is not None else (n,)
    if a.shape!=shape or a.dtype.kind not in "iu":raise ValueError("Invalid graph index")
    return a.astype(np.int64,copy=False)

def prepare(net,labels,a):
    """Check exact native frame/labels and choose bounded deterministic edges."""
    state=net.get("state")
    if state not in {"REVIEW_PENDING","PARTIAL_OR_PARTITIONED"}:return {"state":"UNAVAILABLE","source_state":str(state),"reason":"SOURCE_GRAPH_NOT_REVIEWABLE"},None
    n=len(net["nodes_ijk"]);ne=len(net["edges"])
    if not 0<n<=MAX_NODES or not 0<ne<=MAX_EDGES:return {"state":"UNAVAILABLE","source_state":state,"reason":"EMPTY_OR_GRAPH_BUDGET"},None
    ijk=_integers(net["nodes_ijk"],n,3);edges=_integers(net["edges"],ne,2)
    if np.any(ijk<0) or np.any(ijk>=np.asarray(labels.shape)) or np.any(edges<0) or np.any(edges>=n) or np.any(edges[:,0]==edges[:,1]):raise ValueError("Graph outside native grid")
    coords=np.asarray(net["nodes_ras_mm"],dtype=float);expected=ijk@a[:3,:3].T+a[:3,3]
    if coords.shape!=(n,3) or not np.isfinite(coords).all() or not np.allclose(coords,expected,rtol=0,atol=1e-4):raise ValueError("Graph coordinate mismatch")
    values=_integers(net["node_lobes"],n);seam=np.asarray(net["seam_nodes"])
    if seam.shape!=(n,) or seam.dtype.kind!="b" or not np.array_equal(values,labels[tuple(ijk.T)]):raise ValueError("Graph lobar assignment mismatch")
    # Each source edge is a native 26-neighbour skeleton link; no new connectivity.
    delta=np.abs(ijk[edges[:,1]]-ijk[edges[:,0]])
    if np.any(delta>1) or np.any(~delta.any(axis=1)) or len(np.unique(np.sort(edges,axis=1),axis=0))!=ne:raise ValueError("Invalid graph edge topology")
    p,q=edges.T;eligible=(values[p]>0)&(values[p]==values[q])&~seam[p]&~seam[q]
    groups={};meta={"state":"REVIEW_PENDING","source_state":state,"source_edges":ne,"eligible_edges":int(eligible.sum()),"excluded_edges":int((~eligible).sum()),"lobes":{}}
    if not eligible.any():
        return {**meta,"state":"UNAVAILABLE","reason":"NO_SAME_LOBE_NONSEAM_EDGES"},None
    for j,l in enumerate(LOBES,1):
        ids=np.flatnonzero(eligible&(values[p]==j))
        if not len(ids):meta["lobes"][l]={"eligible_edges":0,"sampled_edges":0,"eligible_source_length_mm":0.,"sampled_source_length_mm":0.};continue
        length=np.linalg.norm(coords[q[ids]]-coords[p[ids]],axis=1);total=float(length.sum())
        take=ids if len(ids)<=MAX_EDGES_PER_LOBE else ids[np.floor((np.arange(MAX_EDGES_PER_LOBE)+.5)*len(ids)/MAX_EDGES_PER_LOBE).astype(int)]
        x,y=coords[p[take]],coords[q[take]];length=np.linalg.norm(y-x,axis=1);sample=float(length.sum())
        groups[l]=(x,y,length,length*total/sample)
        meta["lobes"][l]={"eligible_edges":int(len(ids)),"sampled_edges":int(len(take)),"eligible_source_length_mm":total,"sampled_source_length_mm":sample}
    meta["sampled_edges"]=sum(x["sampled_edges"] for x in meta["lobes"].values())
    if state=="PARTIAL_OR_PARTITIONED" or meta["excluded_edges"] or meta["sampled_edges"]<meta["eligible_edges"]:meta["state"]="PARTIAL_REVIEW_PENDING"
    return meta,groups

def edge_metrics(x,y,length,weight,g,m):
    """Chord length ratio and local effective transverse area J/|F tangent|.
    Area is purely geometric, not a measured lumen diameter or patency.
    """
    from r6_coupled_respiration import map_points
    k=g["knots"];mid=(x+y)/2;t=(k[-1]-mid[:,2])/(k[-1]-k[0]);inside=(t>=0)&(t<=1)
    slab=np.clip(np.searchsorted(k,mid[:,2],side="right")-1,0,len(k)-2)
    amp=np.array([m["transverse_R_amplitude"],m["transverse_A_amplitude"]])
    scales=1+np.clip(t,0,1)[:,None]*amp
    axial=np.where(inside,1+np.asarray(m["axial_strain"])[slab],1.)
    shear=np.where(inside[:,None],-(mid[:,:2]-g["pivot"])*amp/(k[-1]-k[0]),0.)
    tangent=(y-x)/length[:,None]
    F_t=np.column_stack((scales*tangent[:,:2]+shear*tangent[:,2,None],axial*tangent[:,2]))
    local_length=np.linalg.norm(F_t,axis=1);J=scales.prod(axis=1)*axial
    ratio=np.linalg.norm(map_points(y,g,m)-map_points(x,g,m),axis=1)/length
    area=J/local_length;displ=np.linalg.norm(map_points(mid,g,m)-mid,axis=1)
    if not np.all(np.isfinite([ratio,area,displ])) or np.any(ratio<=0) or np.any(area<=0):raise ValueError("Nonpositive network mapping")
    return (ratio,area,displ,weight)

def aggregate(rows):
    if not rows:return None
    r,a,d,w=(np.concatenate([x[i] for x in rows]) for i in range(4))
    return {"length_ratio":float(np.average(r,weights=w)),"effective_area_ratio":float(np.average(a,weights=w)),
            "rms_midpoint_displacement_mm":float(np.sqrt(np.average(d*d,weights=w))),"max_sample_midpoint_displacement_mm":float(d.max())}

def derive(parent,atlas,labels,a,g,frames):
    """Optional graph evidence. Rejected networks never fabricate metrics."""
    parent=Path(parent);path=parent/"network-graph.json";inv=atlas.get("assets",{}).get(GRAPH_REL)
    report={"profile":PROFILE,"geometry_only":True,"feedback_applied":False,"source_graph_sha256":None,"state":"UNAVAILABLE","networks":{},
      "limitations":["Common lung kinematic field applied to published graph edges. Same-lobe non-seam edges only; source graph may be incomplete or partitioned.",
      "Chord length ratio and midpoint effective transverse area ratio J/|F tangent| use source-length weights. Bounded deterministic subsamples are not full-graph extrema.",
      "No measured lumen, independent tissue mechanics, central/hilar tethering, vascular compliance, flow or resistance feedback; no clinical validation."]}
    def unavailable(reason):
        report["networks"]={name:{"state":"UNAVAILABLE","reason":reason} for name in NAMES}
        return report
    if not inv:return unavailable("SOURCE_GRAPH_NOT_PUBLISHED")
    if not path.is_file() or path.is_symlink() or not 0<path.stat().st_size<=MAX_GRAPH_BYTES:return unavailable("SOURCE_GRAPH_MISSING_OR_BUDGET")
    identity=sha(path)
    if inv.get("sha256")!=identity or inv.get("bytes")!=path.stat().st_size:raise ValueError("Source network graph hash mismatch")
    report["source_graph_sha256"]=identity
    doc=json.loads(path.read_text())
    if doc.get("schema")!="pulmo.atlas-networks/1" or doc.get("ct_sha256")!=atlas["ct_sha256"] or doc.get("review")!="PENDING" or doc.get("clinical_navigation_allowed") is not False or doc.get("tile_seams_connected") is not False or doc.get("cross_network_connectivity_inferred") is not False or doc.get("source_shape")!=list(labels.shape) or not np.allclose(doc.get("voxel_to_ras_mm"),a,rtol=0,atol=1e-8) or doc.get("sources")!=atlas.get("sources"):
        raise ValueError("Source network graph lineage mismatch")
    for name in NAMES:
        net=doc.get("networks",{}).get(name)
        if net is None or atlas.get("sources",{}).get(name,{}).get("state")!="AVAILABLE":
            report["networks"][name]={"state":"UNAVAILABLE","reason":"SOURCE_NETWORK_NOT_PUBLISHED"};continue
        try:
            meta,groups=prepare(net,labels,a)
            if groups:
                rows=[]
                for f in frames:
                    results={l:edge_metrics(*v,g,f["deformation"]) for l,v in groups.items()}
                    rows.append({"time_s":f["time_s"],"total":aggregate(list(results.values())),"lobes":{l:aggregate([results[l]]) if l in results else None for l in LOBES}})
                meta["frames"]=rows
            report["networks"][name]=meta
        except (ValueError,TypeError,KeyError,OverflowError):
            report["networks"][name]={"state":"REJECTED","reason":"NETWORK_GEOMETRY_OR_TOPOLOGY_REJECTED"}
    if sha(path)!=identity:raise ValueError("Source network graph changed during experiment")
    states=[q["state"] for q in report["networks"].values()]
    report["state"]="REVIEW_PENDING" if all(x=="REVIEW_PENDING" for x in states) else "PARTIAL_REVIEW_PENDING" if any(x in {"REVIEW_PENDING","PARTIAL_REVIEW_PENDING"} for x in states) else "UNAVAILABLE"
    return report

def validate_evidence(report,frames,graph_sha=None):
    """Publication guard for network evidence shape, states and exact time grid."""
    if report.get("profile")!=PROFILE or report.get("geometry_only") is not True or report.get("feedback_applied") is not False or set(report.get("networks",{}))!=set(NAMES):raise ValueError("Invalid network motion evidence")
    if report.get("source_graph_sha256") is not None and report["source_graph_sha256"]!=graph_sha:raise ValueError("Network graph evidence identity mismatch")
    available=[]
    def check(v):
        if not isinstance(v,dict) or set(v)!=set(METRICS) or any(type(v[k]) not in (int,float) or not np.isfinite(v[k]) or v[k]<0 for k in METRICS) or min(v["length_ratio"],v["effective_area_ratio"])<=0 or v["rms_midpoint_displacement_mm"]>v["max_sample_midpoint_displacement_mm"]+1e-8:raise ValueError("Invalid network motion metric")
    for meta in report["networks"].values():
        state=meta.get("state")
        if state not in {"REVIEW_PENDING","PARTIAL_REVIEW_PENDING","UNAVAILABLE","REJECTED"}:raise ValueError("Unknown network state")
        if state not in {"REVIEW_PENDING","PARTIAL_REVIEW_PENDING"}:
            if "frames" in meta or not isinstance(meta.get("reason"),str):raise ValueError("Unavailable network has motion data")
            continue
        available.append(state)
        if report["source_graph_sha256"] is None or set(meta["lobes"])!=set(LOBES) or not 0<meta["sampled_edges"]<=meta["eligible_edges"]<=meta["source_edges"]<=MAX_EDGES or meta["eligible_edges"]+meta["excluded_edges"]!=meta["source_edges"]:raise ValueError("Network motion sample budget")
        if sum(x["sampled_edges"] for x in meta["lobes"].values())!=meta["sampled_edges"] or sum(x["eligible_edges"] for x in meta["lobes"].values())!=meta["eligible_edges"]:raise ValueError("Network sample inconsistency")
        for l,v in meta["lobes"].items():
            if not 0<=v["sampled_edges"]<=min(MAX_EDGES_PER_LOBE,v["eligible_edges"]) or any(not np.isfinite(v[k]) or v[k]<0 for k in ("eligible_source_length_mm","sampled_source_length_mm")) or (v["sampled_edges"]==0)!=(v["eligible_edges"]==0) or (v["sampled_edges"]==0)!=(v["sampled_source_length_mm"]==0) or v["sampled_source_length_mm"]>v["eligible_source_length_mm"]+1e-8:raise ValueError("Invalid lobar sample")
        if len(meta["frames"])!=len(frames):raise ValueError("Network motion time count")
        for row,f in zip(meta["frames"],frames):
            if row["time_s"]!=f["time_s"] or set(row["lobes"])!=set(LOBES):raise ValueError("Network motion time/region mismatch")
            check(row["total"])
            for l,v in row["lobes"].items():
                if meta["lobes"][l]["sampled_edges"]:check(v)
                elif v is not None:raise ValueError("Metrics for unobserved region")
    expected="REVIEW_PENDING" if len(available)==3 and all(s=="REVIEW_PENDING" for s in available) else "PARTIAL_REVIEW_PENDING" if available else "UNAVAILABLE"
    if report["state"]!=expected:raise ValueError("Network motion state mismatch")
    return True
