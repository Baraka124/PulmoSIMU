"""Import an explicit two-column sensor CSV, align and compare to an RC/FEM result."""
import argparse
import csv
import json
from pathlib import Path
import tempfile
import numpy as np
from computational_assets import checked_file,file_hash
from experimental_measurements import calibrate,compare

MODELS={
    "network":("transient-experiment.json","pulmo.transient-flow-experiment/1","transient-fields.npz"),
    "fem":("transient-fem-experiment.json","pulmo.transient-fem-experiment/1","transient-fem-fields.npz"),
    "vascular":("haemodynamic-experiment.json","pulmo.haemodynamic-experiment/1","haemodynamic-fields.npz")}

def read_sensor(path):
    if path.stat().st_size>16000000:raise ValueError("Sensor CSV exceeds budget")
    rows=[]
    with path.open(newline="",encoding="utf-8") as f:
        reader=csv.reader(f)
        if next(reader,None)!=["time_s","raw_value"]:raise ValueError("CSV must contain time_s,raw_value header")
        for row in reader:
            if len(row)!=2 or len(rows)>=200000:raise ValueError("Invalid sensor row or recording budget")
            rows.append([float(v) for v in row])
    a=np.asarray(rows,dtype=float)
    if a.ndim!=2 or a.shape[1]!=2:raise ValueError("Empty sensor recording")
    return a[:,0],a[:,1]

def run(sensor_csv,model_package,output,config):
    root=Path(model_package).resolve(strict=True);sensor=Path(sensor_csv).resolve(strict=True);out=Path(output).resolve()
    if out.exists() or out==root or root in out.parents:raise ValueError("Separate new output required")
    required={"recording_id","device_id","measurement_source","calibration","model_type","model_manifest_sha256",
      "model_field_sha256","model_channel","max_model_gap_s","measurement_sigma","operator_alignment_attested"}
    if not isinstance(config,dict) or set(config)!=required or config["operator_alignment_attested"] is not True:
        raise ValueError("Explicit device, calibration, channel and alignment required")
    for k in ("recording_id","device_id","measurement_source"):
        if not isinstance(config[k],str) or not config[k].strip() or len(config[k])>128:raise ValueError("Explicit recording metadata required")
    sh=file_hash(sensor)
    t,v=read_sensor(sensor)
    measured,mq=calibrate(t,v,**config["calibration"])
    mode=config["model_type"]
    if mode not in MODELS:raise ValueError("Unsupported model package")
    index_name,schema,asset=MODELS[mode]
    index=checked_file(root,index_name)
    if index.stat().st_size>2000000:raise ValueError("Oversized simulation manifest")
    ih=file_hash(index);meta=json.loads(index.read_text())
    if ih!=config["model_manifest_sha256"] or meta.get("schema")!=schema:raise ValueError("Model identity mismatch")
    p=checked_file(root,asset);info=meta["assets"][asset]
    if info["sha256"]!=config["model_field_sha256"] or p.stat().st_size!=info["bytes"] or p.stat().st_size>150000000 or file_hash(p)!=info["sha256"]:
        raise ValueError("Model field integrity mismatch")
    channel=config["model_channel"]
    if not isinstance(channel,dict) or set(channel)!={"quantity","id"} or type(channel["id"]) is not int or channel["quantity"]!=mq["quantity"]:
        raise ValueError("Matching physical channel and explicit index required")
    ident=channel["id"];quantity=channel["quantity"]
    with np.load(p,allow_pickle=False) as z:
        st=z["times_s"]
        if mode in ("network","vascular"):
            mapping={"pressure":("pressure_Pa","node_ids"),"flow":("flow_m3_s","edge_ids"),"volume":("compliant_volume_m3","node_ids")}
            if quantity not in mapping:raise ValueError("Unsupported network measurement quantity")
            key,ids=mapping[quantity];where=np.flatnonzero(z[ids]==ident)
            if len(where)!=1:raise ValueError("Unknown model channel ID")
            data=z[key]
            if data.ndim!=2 or data.shape!=(len(st),len(z[ids])):raise ValueError("Model channel shape mismatch")
            sv=data[:,where[0]]
        else:
            if quantity=="pressure":
                data=z["node_pressure_Pa"]
                if data.ndim!=2 or not 0<=ident<data.shape[1]:raise ValueError("Unknown FEM pressure node")
                sv=data[:,ident]
            elif quantity=="flow":
                tags=z["boundary_tags"];data=z["boundary_outward_flux_m3_s"]
                if ident<=0 or not np.any(tags==ident) or data.shape!=(len(st),len(tags)):raise ValueError("Unknown FEM pressure patch")
                sv=data[:,tags==ident].sum(axis=1)
            else:raise ValueError("Unsupported FEM measurement quantity")
    fields,cq=compare(measured,st,sv,max_model_gap_s=config["max_model_gap_s"],measurement_sigma=config["measurement_sigma"])
    if file_hash(sensor)!=sh or file_hash(index)!=ih or file_hash(p)!=info["sha256"]:raise ValueError("Input changed during comparison")
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".measurement-",dir=out.parent) as tmp:
        stage=Path(tmp)/"package";stage.mkdir()
        np.savez_compressed(stage/"measurement-fields.npz",**measured,**fields)
        (stage/"experiment.json").write_text(json.dumps(config,indent=2,allow_nan=False))
        manifest={"schema":"pulmo.physical-digital-experiment/1","sensor_csv_sha256":sh,
          "model_manifest_sha256":ih,"model_field_sha256":info["sha256"],
          "ct_sha256":meta["ct_sha256"],"mask_sha256":meta["mask_sha256"],
          "measurement_quality":mq,"comparison_quality":cq,"source_files_rehashed":False,
          "raw_recording_preserved_as_numeric_samples":True,
          "assets":{p.name:{"sha256":file_hash(p),"bytes":p.stat().st_size} for p in stage.iterdir()},
          "review":"PENDING","clinical_navigation_allowed":False}
        (stage/"physical-digital-experiment.json").write_text(json.dumps(manifest,indent=2,allow_nan=False))
        if out.exists():raise ValueError("Output appeared during comparison")
        stage.rename(out)
    return manifest

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("sensor_csv");p.add_argument("model_package");p.add_argument("config_json");p.add_argument("output")
    a=p.parse_args()
    print(json.dumps(run(a.sensor_csv,a.model_package,a.output,json.loads(Path(a.config_json).read_text())),indent=2))
