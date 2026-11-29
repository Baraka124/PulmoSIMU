"""Bounded CT validation subprocess. No credentials, network calls or solver dispatch."""
import os
from pathlib import Path
import resource
import sys

def main():
    resource.setrlimit(resource.RLIMIT_AS,(2*1024**3,2*1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE,(512*1024**2,512*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(90,95))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    os.umask(0o077)
    sys.path.insert(0,str(Path(__file__).resolve().parent/"experimental"/"anatomy"))
    import imaging_intake as intake
    intake.MAX_INPUT=256*1024**2
    intake.MAX_VOLUME=512*1024**2
    intake.MAX_FILES=2048
    source,output,study_id,quantity=sys.argv[1:]
    intake.normalize(source,output,study_id,modality="CT",quantity=quantity or None)

if __name__=="__main__":
    main()
