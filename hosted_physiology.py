"""Execute only a registered case experiment with explicit parameters."""
import json
import os
from pathlib import Path
import resource
import sys

def main():
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE,(128*1024**2,128*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(240,245))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.umask(0o077)
    sys.path.insert(0,str(Path(__file__).resolve().parent/"experimental"/"anatomy"))
    mode,parent,config,output=sys.argv[1:]
    if mode=="cardiopulmonary":
        from r6_cardiopulmonary import run
        run(Path(parent),Path(output),json.loads(Path(config).read_text()));return
    if mode=="coupled_respiration":
        from r6_coupled_respiration import run
        run(Path(parent),Path(output),json.loads(Path(config).read_text()));return
    if mode=="dynamic_respiration":
        from r6_dynamic_respiration import run
        run(Path(parent),Path(output),json.loads(Path(config).read_text()));return
    if mode=="spatial_twin":
        from spatial_twin import run
        run(Path(parent),Path(output),json.loads(Path(config).read_text()));return
    if mode=="regional_twin":
        from regional_twin import run
        run(Path(parent),Path(output),json.loads(Path(config).read_text()));return
    if mode=="prepare_wall_domains":
        from hosted_coupled import prepare
        prepare(Path(parent),Path(output),json.loads(Path(config).read_text()));return
    if mode=="fsi_sensitivity":
        from hosted_science import sensitivity
        sensitivity(Path(parent),Path(output),json.loads(Path(config).read_text()));return
    if mode in ("linear_solid","hyperelastic_solid","coupled_fsi"):
        from hosted_coupled import execute
        execute(mode,Path(parent),Path(output),json.loads(Path(config).read_text()))
        from hosted_science import summarize_fields
        summarize_fields(Path(output),mode);return
    if mode=="steady_airway":
        from anatomical_flow_workflow import run
    elif mode=="transient_airway":
        from transient_flow_workflow import run
    elif mode=="fluid_fem":
        from stokes_workflow import run
    elif mode=="transient_fem":
        from transient_fem_workflow import run
    elif mode in ("arterial_haemodynamics","venous_haemodynamics"):
        from pulmonary_haemodynamics_workflow import run
    else:
        raise ValueError("Unsupported mode")
    run(Path(parent),Path(output),json.loads(Path(config).read_text()))
    from hosted_science import summarize_fields
    summarize_fields(Path(output),mode)

if __name__=="__main__":
    main()

