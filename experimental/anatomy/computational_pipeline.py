"""Local, single-writer, content-bound scientific DAG executor.
No arbitrary commands, automatic clinical approval or cloud scheduling.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import tempfile
from computational_assets import canonical,file_hash,checked_file

NAME=re.compile(r"[a-z][a-z0-9_-]{0,63}")
HASH=re.compile(r"[0-9a-f]{64}")
def digest(obj):return hashlib.sha256(canonical(obj)).hexdigest()

def inventory(root):
    root=Path(root)
    if not root.is_dir() or root.is_symlink():raise ValueError("Expected safe stage directory")
    result={}
    for p in sorted(root.rglob("*")):
        if p.is_symlink():raise ValueError("Symlink in stage output")
        if p.is_file():
            if len(result)>=2048:raise ValueError("Stage file count exceeded")
            result[p.relative_to(root).as_posix()]={"bytes":p.stat().st_size,"sha256":file_hash(p)}
        elif not p.is_dir():raise ValueError("Unsupported stage entry")
    if not result:raise ValueError("Empty stage output")
    return result

def atomic_json(path,obj):
    with tempfile.NamedTemporaryFile(mode="wb",dir=path.parent,delete=False) as f:
        temp=Path(f.name);f.write(canonical(obj));f.flush();os.fsync(f.fileno())
    try:os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()

def compile_plan(plan,operations):
    if not isinstance(plan,dict) or set(plan)!={"schema","case_id","sources","stages"} or plan["schema"]!="pulmo.execution-plan/1" or not isinstance(plan["case_id"],str) or not NAME.fullmatch(plan["case_id"]):
        raise ValueError("Explicit case execution plan required")
    sources=plan["sources"];stages=plan["stages"]
    if not isinstance(sources,dict) or not 1<=len(sources)<=64 or not isinstance(stages,list) or not 1<=len(stages)<=64:raise ValueError("Plan budget exceeded")
    for name,s in sources.items():
        if not NAME.fullmatch(name) or set(s)!={"path","sha256"} or not isinstance(s["path"],str) or not HASH.fullmatch(s["sha256"]):
            raise ValueError("Explicit source identity required")
    byid={}
    for s in stages:
        if set(s)!={"id","operation","inputs","parameters"} or not isinstance(s["id"],str) or not NAME.fullmatch(s["id"]) or s["id"] in byid or s["id"] in sources or s["operation"] not in operations or not isinstance(s["parameters"],dict) or not isinstance(s["inputs"],dict):
            raise ValueError("Invalid or duplicate stage")
        op=operations[s["operation"]]
        if set(s["inputs"])!=set(op["inputs"]):raise ValueError("Stage input contract mismatch")
        for v in s["inputs"].values():
            if not isinstance(v,dict) or set(v) not in ({"source"},{"stage"},{"stage","asset"}):raise ValueError("Explicit dependency reference required")
            if "source" in v and v["source"] not in sources:raise ValueError("Unknown source")
            if "asset" in v and (not isinstance(v["asset"],str) or not v["asset"]):raise ValueError("Invalid asset reference")
        byid[s["id"]]=s
    order=[];done=set()
    while len(done)<len(byid):
        ready=[k for k,s in byid.items() if k not in done and {v["stage"] for v in s["inputs"].values() if "stage" in v}<=done]
        if not ready:raise ValueError("Cyclic or unknown stage dependency")
        for k in sorted(ready):done.add(k);order.append(byid[k])
    return order

def resolve_parameters(value,inputs):
    # Allow deterministic references to generated asset hashes, not arbitrary
    # filesystem paths, Python expressions or inferred physical assumptions.
    if isinstance(value,dict):
        if "$sha256" in value:
            ref=value["$sha256"]
            if set(value)!={"$sha256"} or not isinstance(ref,dict) or set(ref) not in ({"input"},{"input","asset"}) or ref["input"] not in inputs:
                raise ValueError("Invalid parameter digest binding")
            path=inputs[ref["input"]]
            if "asset" in ref:path=checked_file(path,ref["asset"])
            if not path.is_file():raise ValueError("Digest binding requires file")
            return file_hash(path)
        return {k:resolve_parameters(v,inputs) for k,v in value.items()}
    if isinstance(value,list):return [resolve_parameters(v,inputs) for v in value]
    return value

def execute(plan,source_root,workspace,operations,*,engine_revision,approvals=None):
    order=compile_plan(plan,operations)
    if not isinstance(engine_revision,str) or not HASH.fullmatch(engine_revision):raise ValueError("Explicit engine SHA256 revision required")
    approvals={} if approvals is None else approvals
    if not isinstance(approvals,dict) or any(k not in {s["id"] for s in order} or not isinstance(v,str) or not HASH.fullmatch(v) for k,v in approvals.items()):
        raise ValueError("Invalid stage approval digest")
    root=Path(source_root).resolve(strict=True);work=Path(workspace).resolve()
    if root==work or root in work.parents or work in root.parents:raise ValueError("Separate source and execution directories required")
    paths={}
    for name,s in plan["sources"].items():
        p=checked_file(root,s["path"])
        if file_hash(p)!=s["sha256"]:raise ValueError("Source integrity mismatch: "+name)
        paths[name]=p
    work.mkdir(parents=True,exist_ok=True)
    lock=work/".execution-lock"
    try:lock.mkdir()
    except FileExistsError as exc:raise ValueError("Workspace already locked; inspect interrupted writer before removing lock") from exc
    try:
        identity={"plan_sha256":digest(plan),"engine_revision":engine_revision}
        meta=work/"execution.json"
        if meta.exists():
            if json.loads(meta.read_text())!=identity:raise ValueError("Workspace plan or engine revision mismatch")
        else:atomic_json(meta,identity)
        outputs=work/"stages";outputs.mkdir(exist_ok=True)
        status={};receipts={}
        for s in order:
            sid=s["id"];op=operations[s["operation"]];dest=outputs/sid
            deps={v["stage"] for v in s["inputs"].values() if "stage" in v}
            if any(status[k]["state"]!="COMPLETED" for k in deps):
                status[sid]={"state":"WAITING_DEPENDENCY"};continue
            resolved={};identities={}
            for k,v in s["inputs"].items():
                if "source" in v:
                    name=v["source"];resolved[k]=paths[name];identities[k]=plan["sources"][name]["sha256"]
                    if file_hash(resolved[k])!=identities[k]:raise ValueError("Source changed during execution")
                else:
                    dep=v["stage"];package=outputs/dep/"package"
                    if inventory(package)!=receipts[dep]["assets"]:raise ValueError("Dependency output integrity mismatch")
                    resolved[k]=checked_file(package,v["asset"]) if "asset" in v else package
                    identities[k]=file_hash(resolved[k]) if "asset" in v else digest(receipts[dep]["assets"])
            params=resolve_parameters(s["parameters"],resolved)
            key=digest({"case":plan["case_id"],"stage":s,"inputs":identities,"resolved_parameters":params,"engine_revision":engine_revision})
            if dest.exists():
                receipt=json.loads(checked_file(dest,"receipt.json").read_text())
                if receipt.get("execution_key")!=key or receipt.get("assets")!=inventory(dest/"package"):
                    raise ValueError("Existing stage receipt or output integrity mismatch: "+sid)
                if op["approval"] and approvals.get(sid)!=key:raise ValueError("Existing gated stage requires original approval: "+sid)
                receipts[sid]=receipt;status[sid]={"state":"COMPLETED","execution_key":key,"reused":True};continue
            if op["approval"] and approvals.get(sid)!=key:
                status[sid]={"state":"WAITING_APPROVAL","execution_key":key};continue
            try:
                with tempfile.TemporaryDirectory(prefix=".stage-",dir=outputs) as tmp:
                    stage=Path(tmp)/"stage";stage.mkdir()
                    op["run"](resolved,stage/"package",params)
                    for name,p in paths.items():
                        if file_hash(p)!=plan["sources"][name]["sha256"]:raise ValueError("Source changed during execution")
                    for dep in deps:
                        if inventory(outputs/dep/"package")!=receipts[dep]["assets"]:raise ValueError("Dependency changed during execution")
                    receipt={"execution_key":key,"assets":inventory(stage/"package"),"operation":s["operation"],"input_hashes":identities}
                    atomic_json(stage/"receipt.json",receipt)
                    if dest.exists():raise ValueError("Stage output appeared during execution")
                    stage.rename(dest)
                receipts[sid]=receipt;status[sid]={"state":"COMPLETED","execution_key":key,"reused":False}
            except Exception as exc:
                status[sid]={"state":"FAILED","error_type":type(exc).__name__,"message":str(exc)[:500]}
            atomic_json(work/"progress.json",status)
        report={"schema":"pulmo.execution-report/1",**identity,"case_id":plan["case_id"],"stages":status,
                "all_completed":all(v["state"]=="COMPLETED" for v in status.values()),"clinical_navigation_allowed":False}
        atomic_json(work/"progress.json",status);atomic_json(work/"report.json",report)
        return report
    finally:lock.rmdir()
