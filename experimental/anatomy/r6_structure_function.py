"""R6.F31–33: geometry-only hydraulic indicators and regional model comparison."""
import math
import numpy as np

LOBES=("LUL","LLL","RUL","RML","RLL")
SCHEMA="pulmo.atlas-hydraulic-quality/1"

def stats(v):
    if not len(v):return {"count":0,"median":None,"p05":None,"p95":None}
    if not np.isfinite(v).all():raise ValueError("Nonfinite geometry")
    return {"count":int(len(v)),"median":float(np.median(v)),"p05":float(np.percentile(v,5)),"p95":float(np.percentile(v,95))}

def hydraulic_network(g):
    if not g or not len(g["nodes_ras_mm"]):
        return {"state":g["state"] if g else "SOURCE_UNAVAILABLE","lobes":{}}
    xyz=np.asarray(g["nodes_ras_mm"],dtype=float)
    r=np.asarray(g["radii_mm"],dtype=float)*.001
    n=len(xyz)
    e=np.asarray(g["edges"],dtype=int).reshape(-1,2)
    s=np.asarray(g["seam_nodes"],dtype=bool)
    l=np.asarray(g["node_lobes"],dtype=int)
    if xyz.shape!=(n,3) or r.shape!=(n,) or s.shape!=(n,) or l.shape!=(n,) or not np.isfinite(xyz).all() or not np.isfinite(r).all() or np.any(r<=0) or np.any((l<0)|(l>5)) or np.any((e<0)|(e>=n)):
        raise ValueError("Invalid source geometry")
    u,v=e.T
    length=np.linalg.norm(xyz[u]-xyz[v],axis=1)*.001
    if np.any(length<=0):raise ValueError("Zero-length edge")
    # Same discrete quadrature as spatial_twin.graph. Units m^-3; multiply by explicit dynamic viscosity for resistance.
    factor=8/math.pi*length*(r[u]**-4+r[v]**-4)/2
    if not np.isfinite(factor).all():raise ValueError("Invalid hydraulic factor")
    seam=s[u]|s[v]
    unassigned=(l[u]==0)|(l[v]==0)
    cross=l[u]!=l[v]
    eligible=~(seam|unassigned|cross)
    rows={}
    for i,name in enumerate(LOBES,1):
        ids=eligible&(l[u]==i)
        f=factor[ids]
        d=stats(f)
        rows[name]={"edge_count":int(ids.sum()),"edge_length_mm":float(length[ids].sum()*1000),
                    "edge_hydraulic_factor_m_inv3":d,
                    "radius_scale_sensitivity_median_m_inv3":{str(k):d["median"]/k**4 if d["median"] is not None else None for k in (.8,1.,1.2)},
                    "endpoint_minimum_EDT_radius_mm":stats(np.minimum(r[u[ids]],r[v[ids]])*1000)}
    return {"state":g["state"],"total_edges":len(e),"eligible_edges":int(eligible.sum()),
            "excluded_seam_edges":int(seam.sum()),"excluded_unassigned_edges_after_seam":int((~seam&unassigned).sum()),
            "excluded_cross_lobe_edges_after_seam_unassigned":int((~seam&~unassigned&cross).sum()),
            "eligible_length_fraction":float(length[eligible].sum()/length.sum()) if len(e) else None,"lobes":rows}

def report(networks,ct_sha,sources,graph_sha):
    return {"schema":SCHEMA,"ct_sha256":ct_sha,"graph_sha256":graph_sha,
            "source_hashes":{k:v.get("sha256") for k,v in sources.items()},
            "review":"PENDING","clinical_validation":False,"clinical_navigation_allowed":False,
            "state":"REVIEW_PENDING","networks":{k:hydraulic_network(networks.get(k)) for k in ("airway","artery","vein")},
            "limitations":["EDT-derived radius and discrete edge length are geometric proxies, not measured luminal dimensions.",
                           "Edge medians are descriptive, not equivalent lobar resistance; no series/parallel aggregation or flow inference.",
                           "Only edges with both endpoints in one nonzero lobe and no seam endpoint are included; not proof of complete coverage.",
                           "Uniform radius scales 0.8, 1.0, 1.2 are illustrative deterministic sensitivity, not confidence intervals."]}

def compare(context,baseline,scenarios,hydraulic=None):
    """Align independent evidence and explicit circuit results by canonical lobe, never fit one to the other."""
    total=sum(x["lobe_voxels"] for x in context.values())
    rows={}
    for l in LOBES:
        c=context[l]; b=baseline["lobes"][l]
        metrics=("fresh_ventilation_L_min","blood_flow_L_min","V_Q")
        values={k:[b[k],*(s["lobes"][l][k] for s in scenarios)] for k in metrics}
        geom={}
        if hydraulic and hydraulic.get("state")=="REVIEW_PENDING":
            for k,net in hydraulic["networks"].items():
                row=net.get("lobes",{}).get(l)
                if row:geom[k]={"state":net["state"],"edge_count":row["edge_count"],"median_factor_m_inv3":row["edge_hydraulic_factor_m_inv3"]["median"]}
        rows[l]={"labeled_volume_fraction":c["lobe_voxels"]/total if total else None,
                 "unassigned_territory_fraction":c["unassigned_voxels"]/c["lobe_voxels"] if c["lobe_voxels"] else None,
                 "mask_volumes_ml":c["mask_volumes_ml"],"geometry":geom,
                 "baseline_model":{k:b[k] for k in (*metrics,"ventilation_fraction","perfusion_fraction","airway_resistance_Pa_s_m3","vascular_resistance_Pa_s_m3")},
                 "scenario_envelope":{k:{"min":min(v),"max":max(v)} for k,v in values.items()}}
    return {"lobes":rows,"scenario_count":len(scenarios),"hydraulic_state":hydraulic.get("state") if hydraulic else "NOT_PUBLISHED",
            "hydraulic_sha256":None,"interpretation":"Anatomical fractions and modeled flow fractions have different meanings. Scenario extrema are not confidence intervals; no CT calibration or clinical prediction."}
