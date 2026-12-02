"""PHY11: export bounded actual solved network samples for local XR console review."""
import argparse
import json
from pathlib import Path
import numpy as np
from computational_assets import checked_file,file_hash

def export(package,output):
    root=Path(package).resolve(strict=True);out=Path(output).resolve()
    if out.exists() or out==root or root in out.parents:raise ValueError("Separate new output file required")
    mp=checked_file(root,"transient-experiment.json");mh=file_hash(mp)
    if mp.stat().st_size>262144:raise ValueError("Oversized manifest")
    m=json.loads(mp.read_text())
    if m.get("schema")!="pulmo.transient-flow-experiment/1" or m.get("clinical_navigation_allowed") is not False:raise ValueError("Research transient result required")
    p=checked_file(root,"transient-trace.json");h=file_hash(p);a=m["assets"]["transient-trace.json"]
    if p.stat().st_size!=a["bytes"] or p.stat().st_size>2000000 or h!=a["sha256"]:raise ValueError("Trace integrity mismatch")
    d=json.loads(p.read_text());t=np.asarray(d["times_s"],dtype=float)
    if d.get("schema")!="pulmo.transient-trace/1" or t.ndim!=1 or not 2<=len(t)<=402 or not np.isfinite(t).all() or t[0]!=0 or np.any(np.diff(t)<=0) or t[-1]>300:raise ValueError("Invalid retained time grid")
    channels=[]
    for group,key,unit,bound in (("nodes","pressure_Pa","Pa",1e7),("edges","flow_m3_s","m³/s",1)):
        entries=d[group]
        if not isinstance(entries,list) or not 1<=len(entries)<=8 or len({e["id"] for e in entries})!=len(entries):raise ValueError("Invalid channel inventory")
        for e in entries:
            values=np.asarray(e[key],dtype=float)
            if type(e["id"]) is not int or e["id"]<0 or values.shape!=t.shape or not np.isfinite(values).all() or np.any(np.abs(values)>bound):raise ValueError("Invalid retained channel")
            channels.append({"quantity":key,"id":e["id"],"unit":unit,"values":values.tolist(),"range":[float(values.min()),float(values.max())]})
    if type(m.get("time_samples")) is not int or not len(t)<=m["time_samples"]<=10001:raise ValueError("Invalid solved count")
    result={"schema":"pulmo.computed-physiology-review/1","classification":"COMPUTED_NETWORK_SAMPLES","manifest_sha256":mh,"trace_sha256":h,"times_s":t.tolist(),"solved_count":m["time_samples"],"channels":channels,"package_trace_hash_checked":True,"full_fields_verified":False,"anatomy_overlay_allowed":False,"clinical_validated":False}
    if file_hash(mp)!=mh or file_hash(p)!=h:raise ValueError("Package changed during export")
    with out.open("x",encoding="utf-8") as f:json.dump(result,f,allow_nan=False,separators=(",",":"))
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("package");p.add_argument("output");a=p.parse_args();export(a.package,a.output)
