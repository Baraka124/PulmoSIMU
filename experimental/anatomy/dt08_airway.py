"""DT.08.3 preflight: source-bound rooted airway tree, steady laminar research indicators.

Strictly refuses incomplete or ambiguous native graphs. No seam repair, segmentation,
patient calibration, physiological ventilation, or extrapolation of missing branches.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import numpy as np
from spatial_twin import graph as geometry, solve

LOBES = ("LUL", "LLL", "RUL", "RML", "RLL")
SCHEMA = "pulmo.dt08-airway-preflight/1"
def check(ok, message):
    if not ok:
        raise ValueError(message)

def valid_hash(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None

def analyze(anatomy, graph_bytes, receipt, parameters):
    """Graph bytes and source masks must share an independently supplied receipt.

    Report identity and graph metadata are cross-checked, not clinically certified.
    The input graph remains a provider skeleton and EDT geometry candidate.
    """
    check(anatomy.get("schema") == "pulmo.dt08-source-anatomy/1"
          and anatomy.get("state") == "NATIVE_LOBES_REVIEW_PENDING"
          and anatomy.get("clinical_validated") is False
          and anatomy.get("anatomical_review") == "PENDING"
          and anatomy.get("lobar") and anatomy["lobar"].get("flags") == [],
          "Verified native five-lobe candidate required")
    check(all(valid_hash(receipt.get(k)) for k in ("ct_sha256","lobes_sha256","airway_sha256","graph_sha256"))
          and receipt.get("same_source_attested") is True,
          "Independent CT, lobes, airway and graph receipt identities required")
    check(receipt["ct_sha256"] == anatomy.get("ct_sha256")
          and receipt["lobes_sha256"] == anatomy.get("lobes_sha256"),
          "Anatomical report lineage mismatch")
    check(isinstance(graph_bytes, bytes) and 0 < len(graph_bytes) <= 128*1024**2
          and hashlib.sha256(graph_bytes).hexdigest() == receipt["graph_sha256"],
          "Graph byte identity mismatch or budget exceeded")
    atlas = json.loads(graph_bytes)
    check(atlas.get("schema") == "pulmo.atlas-networks/1"
          and atlas.get("ct_sha256") == receipt["ct_sha256"]
          and atlas.get("review") == "PENDING"
          and atlas.get("clinical_navigation_allowed") is False
          and atlas.get("tile_seams_connected") is False,
          "Native graph receipt or review state mismatch")
    for k in ("lobes","airway"):
        source = atlas.get("sources",{}).get(k,{})
        check(source.get("state") == "AVAILABLE" and source.get("sha256") == receipt[k+"_sha256"],
              "Source mask lineage mismatch: "+k)
    grid = anatomy["grid"]
    a = np.asarray(grid["affine_ras_mm"], dtype=float)
    shape = np.asarray(grid["shape"], dtype=int)
    check(shape.shape == (3,) and np.all(shape >= 2) and math.prod(shape.tolist()) <= 60_000_000
          and atlas.get("source_shape") == shape.tolist()
          and a.shape == (4,4) and np.isfinite(a).all()
          and np.allclose(a,atlas["voxel_to_ras_mm"],rtol=0,atol=1e-4),
          "Graph native frame mismatch")
    net = atlas.get("networks",{}).get("airway")
    check(net and net.get("state") == "REVIEW_PENDING" and net.get("tile_seams_connected") is False
          and not net.get("blocked_input_voxels",0) and len(net.get("tiles",[])) == 1
          and net.get("foreground_voxels",0) > 0
          and net.get("skeletonized_input_voxels") == net.get("foreground_voxels"),
          "Airway graph missing, blocked or partitioned")
    ijk = np.asarray(net["nodes_ijk"])
    edges = np.asarray(net["edges"])
    nodes = len(ijk)
    check(2 <= nodes <= 100_000 and ijk.shape == (nodes,3) and np.issubdtype(ijk.dtype,np.integer)
          and np.all(ijk>=0) and np.all(ijk<shape) and len(np.unique(ijk,axis=0)) == nodes,
          "Invalid native node indices")
    check(edges.shape == (nodes-1,2) and np.issubdtype(edges.dtype,np.integer)
          and np.all(edges>=0) and np.all(edges<nodes)
          and np.all(edges[:,0]!=edges[:,1])
          and len(np.unique(np.sort(edges,axis=1),axis=0)) == len(edges)
          and np.all(np.abs(ijk[edges[:,0]]-ijk[edges[:,1]]) <= 1),
          "Expected an acyclic native-neighbor tree candidate without duplicate edges")
    check(np.asarray(net["seam_nodes"]).dtype == np.bool_
          and np.asarray(net["node_lobes"]).dtype.kind in "iu"
          and np.asarray(net["degrees"]).dtype.kind in "iu",
          "Invalid native graph metadata types")
    xyz,edges,geom,degree,seam,lobes = geometry(net)
    check(np.allclose(xyz,ijk@a[:3,:3].T+a[:3,3],rtol=0,atol=1e-4)
          and not seam.any() and np.all((lobes>=0)&(lobes<=5)),
          "Graph coordinates, seam or lobe metadata rejected")
    # Edge count alone does not establish connectivity; do not allow disconnected cycles.
    adjacency = [[] for _ in range(nodes)]
    for u,v in edges: adjacency[u].append(v); adjacency[v].append(u)
    visited = {0}; todo = [0]
    while todo:
        for i in adjacency[todo.pop()]:
            if i not in visited: visited.add(i); todo.append(i)
    check(len(visited)==nodes, "Disconnected airway graph")
    root = parameters.get("root_node_id")
    check(type(root) is int and 0<=root<nodes and degree[root]==1
          and parameters.get("root_attested") is True,
          "Explicit reviewed inlet terminal required")
    terminals = np.flatnonzero(degree==1).tolist();terminals.remove(root)
    check(terminals and set(lobes[terminals].tolist()) == set(range(1,6)),
          "Every distal terminal must have a source lobe and all five lobes must be represented")
    check(parameters.get("boundary_basis") == "ASSUMED_RESEARCH"
          and parameters.get("terminal_pressure_Pa") is not None,
          "Explicit research boundary assumptions required")
    mu, pin, pout = (parameters.get(k) for k in ("dynamic_viscosity_Pa_s","inlet_pressure_Pa","terminal_pressure_Pa"))
    check(all(type(x) in (float,int) and math.isfinite(x) for x in (mu,pin,pout))
          and 1e-6 <= mu <= 1e-3 and -1e5<=pout<pin<=1e5, "Invalid pressure or viscosity inputs")
    p,q,flux,active,residual = solve(nodes,edges,geom*mu,{root:pin,**{i:pout for i in terminals}})
    inflow=float(flux[root]);outflow=float(-sum(flux[terminals]))
    check(active.all() and inflow>0 and (flux[terminals]<=1e-14).all()
          and abs(inflow-outflow)<=max(1e-14,inflow*1e-7),"Flow balance or coverage rejected")
    rows = {name:{"terminal_count":sum(lobes[i]==j for i in terminals).item(),
                  "terminal_flow_L_min":float(-60000*sum(flux[i] for i in terminals if lobes[i]==j))}
            for j,name in enumerate(LOBES,1)}
    return {"schema":SCHEMA,"state":"STEADY_RESEARCH_ONLY_REVIEW_PENDING","clinical_validated":False,
            "source_receipt":{k:receipt[k] for k in ("ct_sha256","lobes_sha256","airway_sha256","graph_sha256")},
            "nodes":nodes,"edges":len(edges),"root_node_id":root,"terminal_count":len(terminals),
            "root_inflow_L_min":inflow*60000,"terminal_outflow_L_min":outflow*60000,
            "equivalent_resistance_Pa_s_m3":(pin-pout)/inflow,"max_internal_mass_residual_m3_s":residual,
            "boundary_mass_residual_m3_s":abs(inflow-outflow),"lobes":rows,
            "assumptions":["Rigid, laminar, steady circular-tube Poiseuille model",
                           "EDT radii are geometric estimates; source anatomy remains review pending",
                           "All distal pressures set to a common assumed value; no measured alveolar pressure",
                           "Terminal flow is not tidal ventilation, gas exchange, or a clinical prediction"]}

if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("anatomy","graph","receipt","parameters"):p.add_argument(name,type=Path)
    args=p.parse_args()
    print(json.dumps(analyze(json.loads(args.anatomy.read_text()),args.graph.read_bytes(),
                             json.loads(args.receipt.read_text()),json.loads(args.parameters.read_text())),
                     allow_nan=False,indent=2))
