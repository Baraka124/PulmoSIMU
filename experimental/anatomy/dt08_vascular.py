"""DT.08.4 engineering preflight: independent source-native artery/vein networks.

Only operator-attested distal pairs with explicit *assumed* microvascular resistance
couple the two source graphs. No cross-network edges inferred from spatial proximity.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import numpy as np
from dt08_airway import check, valid_hash, LOBES
from spatial_twin import graph as geometry, solve

SCHEMA="pulmo.dt08-vascular-preflight/1"

def native_tree(net,shape,a):
    check(net and net.get("state")=="REVIEW_PENDING" and net.get("tile_seams_connected") is False
          and not net.get("blocked_input_voxels",0) and len(net.get("tiles",[]))==1
          and net.get("foreground_voxels",0)>0 and net.get("skeletonized_input_voxels")==net.get("foreground_voxels"),
          "Vascular graph missing, blocked or partitioned")
    ijk=np.asarray(net["nodes_ijk"]);edges=np.asarray(net["edges"]);n=len(ijk)
    check(2<=n<=100_000 and ijk.shape==(n,3) and np.issubdtype(ijk.dtype,np.integer)
          and np.all(ijk>=0) and np.all(ijk<shape) and len(np.unique(ijk,axis=0))==n,"Invalid native node indices")
    check(edges.shape==(n-1,2) and np.issubdtype(edges.dtype,np.integer) and np.all(edges>=0)
          and np.all(edges<n) and np.all(edges[:,0]!=edges[:,1]) and len(np.unique(np.sort(edges,axis=1),axis=0))==n-1
          and np.all(np.abs(ijk[edges[:,0]]-ijk[edges[:,1]])<=1),"Expected native-neighbor tree without duplicate edges")
    check(np.asarray(net["seam_nodes"]).dtype==np.bool_ and np.asarray(net["node_lobes"]).dtype.kind in "iu"
          and np.asarray(net["degrees"]).dtype.kind in "iu","Invalid native graph metadata")
    xyz,edges,geom,degree,seam,lobes=geometry(net)
    check(np.allclose(xyz,ijk@a[:3,:3].T+a[:3,3],rtol=0,atol=1e-4)
          and not seam.any() and np.all((lobes>=0)&(lobes<=5)),"Coordinates, lobe or seam rejected")
    adj=[[] for _ in range(n)]
    for u,v in edges:adj[u].append(v);adj[v].append(u)
    visited={0};todo=[0]
    while todo:
        for i in adj[todo.pop()]:
            if i not in visited:visited.add(i);todo.append(i)
    check(len(visited)==n,"Disconnected vascular graph")
    return n,edges,geom,degree,lobes

def analyze(anatomy,graph_bytes,receipt,parameters):
    check(anatomy.get("schema")=="pulmo.dt08-source-anatomy/1" and anatomy.get("state")=="NATIVE_LOBES_REVIEW_PENDING"
          and anatomy.get("clinical_validated") is False and anatomy.get("anatomical_review")=="PENDING"
          and anatomy.get("lobar") and anatomy["lobar"].get("flags")==[],"Verified five-lobe candidate required")
    identities=("ct_sha256","lobes_sha256","artery_sha256","vein_sha256","graph_sha256")
    check(all(valid_hash(receipt.get(k)) for k in identities) and receipt.get("same_source_attested") is True
          and len(set(receipt[k] for k in identities))==len(identities),"Distinct complete source receipt identities required")
    check(receipt["ct_sha256"]==anatomy.get("ct_sha256") and receipt["lobes_sha256"]==anatomy.get("lobes_sha256"),
          "Anatomic lineage mismatch")
    check(isinstance(graph_bytes,bytes) and 0<len(graph_bytes)<=128*1024**2
          and hashlib.sha256(graph_bytes).hexdigest()==receipt["graph_sha256"],"Graph identity or size mismatch")
    atlas=json.loads(graph_bytes)
    check(atlas.get("schema")=="pulmo.atlas-networks/1" and atlas.get("ct_sha256")==receipt["ct_sha256"]
          and atlas.get("review")=="PENDING" and atlas.get("clinical_navigation_allowed") is False
          and atlas.get("tile_seams_connected") is False and atlas.get("cross_network_connectivity_inferred") is False,
          "Graph source or review state mismatch")
    for k in ("lobes","artery","vein"):
        s=atlas.get("sources",{}).get(k,{})
        check(s.get("state")=="AVAILABLE" and s.get("sha256")==receipt[k+"_sha256"],"Missing or mismatched mask: "+k)
    grid=anatomy["grid"];a=np.asarray(grid["affine_ras_mm"],dtype=float);shape=np.asarray(grid["shape"],dtype=int)
    check(shape.shape==(3,) and np.all(shape>=2) and math.prod(shape.tolist())<=60_000_000 and atlas.get("source_shape")==shape.tolist()
          and a.shape==(4,4) and np.isfinite(a).all() and np.allclose(a,atlas["voxel_to_ras_mm"],rtol=0,atol=1e-4),"Native grid mismatch")
    nets={k:native_tree(atlas.get("networks",{}).get(k),shape,a) for k in ("artery","vein")}
    check(parameters.get("roots_attested") is True and parameters.get("terminal_pairs_attested") is True
          and parameters.get("boundary_basis")=="ASSUMED_RESEARCH","Explicit research roots, pairs and boundary required")
    roots=parameters.get("roots");check(isinstance(roots,dict) and set(roots)=={"artery","vein"},"Two explicit source roots required")
    distal={}
    for k,(n,e,g,d,l) in nets.items():
        root=roots[k];check(type(root) is int and 0<=root<n and d[root]==1,"Root must be a non-seam terminal")
        distal[k]=set(np.flatnonzero(d==1).tolist())-{root}
        check(distal[k] and set(l[list(distal[k])].tolist())==set(range(1,6)),"All distal terminals must have source lobe identity, all five lobes represented")
    pairs=parameters.get("terminal_pairs");check(isinstance(pairs,list) and 1<=len(pairs)<=4096,"Explicit terminal pair budget")
    used={k:set() for k in nets};links=[];res=[];labels=[]
    for p in pairs:
        check(isinstance(p,dict) and set(p)=={"artery_node_id","vein_node_id","microvascular_resistance_Pa_s_m3"},"Explicit microvascular pair and resistance required")
        u,v=p["artery_node_id"],p["vein_node_id"];r=p["microvascular_resistance_Pa_s_m3"]
        check(type(u) is int and type(v) is int and u in distal["artery"] and v in distal["vein"]
              and u not in used["artery"] and v not in used["vein"],"Invalid or duplicate terminal pairing")
        l=nets["artery"][4][u];check(l==nets["vein"][4][v] and l>0,"Only same-lobe pairs permitted")
        check(type(r) in (int,float) and math.isfinite(r) and 1e3<=r<=1e15,"Positive explicit microvascular resistance required")
        used["artery"].add(u);used["vein"].add(v)
        links.append([u,v+nets["artery"][0]]);res.append(r);labels.append(int(l))
    check(all(used[k]==distal[k] for k in nets),"Unpaired distal paths remain unresolved; full-coverage preflight withheld")
    mu,pin,pout=(parameters.get(k) for k in ("blood_viscosity_Pa_s","arterial_pressure_Pa","venous_pressure_Pa"))
    check(all(type(x) in (int,float) and math.isfinite(x) for x in (mu,pin,pout)) and 1e-4<=mu<=.1 and -1e5<=pout<pin<=1e5,
          "Invalid research pressure or viscosity")
    na,ae,ag,_,_=nets["artery"];nv,ve,vg,_,_=nets["vein"]
    combined=np.vstack((ae,ve+na,np.asarray(links,dtype=int)))
    p,q,flux,active,residual=solve(na+nv,combined,np.r_[ag*mu,vg*mu,res],{roots["artery"]:pin,roots["vein"]+na:pout})
    inflow=float(flux[roots["artery"]]);outflow=float(-flux[roots["vein"]+na]);micro=q[-len(links):]
    check(active.all() and inflow>0 and (micro>=-1e-14).all() and abs(inflow-outflow)<=max(1e-14,inflow*1e-7)
          and abs(float(micro.sum())-inflow)<=max(1e-14,inflow*1e-7),"Vascular flow or mass balance rejected")
    rows={name:{"paired_distal_terminals":labels.count(j),"conditional_flow_L_min":float(60000*sum(v for k,v in zip(labels,micro) if k==j))}
          for j,name in enumerate(LOBES,1)}
    return {"schema":SCHEMA,"state":"STEADY_RESEARCH_ONLY_REVIEW_PENDING","clinical_validated":False,
            "source_receipt":{k:receipt[k] for k in identities},"arterial_nodes":na,"venous_nodes":nv,"paired_distal_terminals":len(pairs),
            "arterial_inflow_L_min":inflow*60000,"venous_outflow_L_min":outflow*60000,
            "paired_terminal_flow_L_min":float(micro.sum()*60000),"equivalent_resistance_Pa_s_m3":(pin-pout)/inflow,
            "max_internal_mass_residual_m3_s":residual,"boundary_mass_residual_m3_s":abs(inflow-outflow),"lobes":rows,
            "assumptions":["Separate source arterial and venous native skeletons; no inferred anatomical connections",
                           "Explicit assumed microvascular bridges, not source-reconstructed capillaries",
                           "Rigid circular tubes, steady laminar flow; EDT radius proxy",
                           "Assumed viscosity and pressure boundary, not measured perfusion or a clinical prediction"]}

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("anatomy","graph","receipt","parameters"):p.add_argument(name,type=Path)
    args=p.parse_args()
    print(json.dumps(analyze(json.loads(args.anatomy.read_text()),args.graph.read_bytes(),
                             json.loads(args.receipt.read_text()),json.loads(args.parameters.read_text())),allow_nan=False,indent=2))
