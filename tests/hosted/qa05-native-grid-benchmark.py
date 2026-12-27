"""QA.05: full-size manufactured occupancy + coupled mechanics; no CT voxels."""
import hashlib, json, os, platform, resource, sys, time
from pathlib import Path
import numpy as np
import scipy
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"experimental"/"anatomy"))
from atlas_territories import lobe_geometry
from r6_coupled_respiration import LOBES, geometry3, mechanics, cycle_evidence

def elapsed(fn):
    start=time.perf_counter(); result=fn(); return result, time.perf_counter()-start

def labels():
    # Nominal acquisition size and spacing from the historical research manifest.
    # Analytic disjoint lobar regions, not derived from patient anatomy.
    x,y=np.ogrid[:512,:512]; lab=np.zeros((512,512,150),np.uint8)
    left=((x-150)/95)**2+((y-256)/140)**2
    right=((x-362)/95)**2+((y-256)/140)**2
    for z in range(150):
        zl=(z-74)/62
        a=left+zl**2<=1; b=right+zl**2<=1
        lab[:,:,z][a]=1 if z>=73 else 2
        lab[:,:,z][b]=3 if z>=93 else 4 if z>=72 else 5
    return lab

def main():
    report={"schema":"pulmo.qa05.native-grid/1","scope":"MANUFACTURED_NOT_REAL_CT","baseline":"3a956bcebe44386b1a85625b96a817d12c802772","runtime":{"platform":platform.platform(),"python":platform.python_version(),"numpy":np.__version__,"scipy":scipy.__version__,"logical_cpu_count":os.cpu_count()},"clinical_validated":False,"surface_extraction_measured":False}
    lab,gen=elapsed(labels); affine=np.diag([.5429688096046448,.5429688096046448,2.,1.]); before=hashlib.sha256(lab.tobytes()).hexdigest()
    a,geo=elapsed(lambda:lobe_geometry(lab,affine))
    g,coupled_geo=elapsed(lambda:geometry3(lab,affine))
    assert np.array_equal(g["counts"],np.bincount(lab.ravel(),minlength=6)[1:])
    assert np.allclose(g["weights"].sum(axis=1),1)
    p={"mechanics":{"operator_parameters_attested":True,"parameter_source":"ASSUMED_RESEARCH","period_s":4,"cycles":8,"steps_per_cycle":100,"airway_opening_pressure_Pa":0,"pleural_pressure_swing_Pa":250,"central_resistance_Pa_s_m3":2e5,"lobes":{l:{"reference_gas_volume_ml":800,"compliance_ml_Pa":.5,"resistance_Pa_s_m3":8e5,"regional_effort_factor":1} for l in LOBES}},"boundary":{"max_radial_wall_displacement_mm":5,"max_diaphragm_displacement_mm":5,"lateral_share":.25,"anterior_share":.25},"feedback":{"radius_exponent":1/3,"length_exponent":1/3},"inspiration_fraction":.4}
    scenarios=[]
    for name in ["reference","regional_airway_resistance_x4"]:
        if name!="reference":p["mechanics"]["lobes"]["RLL"]["resistance_Pa_s_m3"]*=4
        (frames,summary),sec=elapsed(lambda:mechanics(p,g))
        assert len(frames)==101
        assert all(f["deformation"]["jacobian_min"]>0 for f in frames)
        assert all(abs(f["volume_balance_residual_m3"])<=1e-12 for f in frames)
        assert np.isclose(frames[-1]["time_s"],4)
        assert all(np.isfinite(f["volume_ml"]).all() and min(f["volume_ml"])>0 for f in frames)
        scenarios.append({"scenario":name,"solve_s":sec,"simulated_steps":800,"stored_frames":len(frames),"max_pressure_residual_Pa":max(f["pressure_balance_residual_Pa"] for f in frames),"max_volume_residual_m3":max(f["volume_balance_residual_m3"] for f in frames),"min_jacobian":min(f["deformation"]["jacobian_min"] for f in frames),"cycle":cycle_evidence(frames,p),"lobar_summary":summary})
    assert scenarios[1]["lobar_summary"]["RLL"]["volume_excursion_ml"]<scenarios[0]["lobar_summary"]["RLL"]["volume_excursion_ml"]
    assert hashlib.sha256(lab.tobytes()).hexdigest()==before
    report.update({"shape":list(lab.shape),"spacing_mm":np.diag(affine)[:3].tolist(),"label_bytes":lab.nbytes,"label_sha256":before,"counts":dict(zip(LOBES,map(int,g["counts"]))),"label_generation_s":gen,"native_lobe_geometry_s":geo,"coupled_geometry_preparation_s":coupled_geo,"peak_RSS_kib_linux":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,"scenarios":scenarios,"status":"PASS_ENGINEERING"})
    print(json.dumps(report,indent=2,allow_nan=False))
if __name__=="__main__":main()
