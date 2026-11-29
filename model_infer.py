"""CPU inference entrypoint. Model cache is immutable; config is case-local."""
import importlib.metadata as md
import os
from pathlib import Path
import sys

# Defense in depth only. Native code is not contained by Python audit hooks.
def audit(event,args):
    if event in ("socket.getaddrinfo","socket.gethostbyname","socket.gethostbyaddr","socket.getnameinfo"):
        raise PermissionError("Inference DNS prohibited")
    if event=="socket.__new__" and args[1] not in (1,):
        raise PermissionError("Inference network socket prohibited")
sys.addaudithook(audit)

def main():
    if md.version("TotalSegmentator")!="2.13.0": raise RuntimeError("Wrong provider")
    import torch
    if torch.version.cuda is not None: raise RuntimeError("CPU only")
    import totalsegmentator.python_api as api
    api.send_usage_stats=lambda *a,**k: None
    # Missing weights are fatal; never try an implicit download at runtime.
    api.download_pretrained_weights=lambda *a,**k: None
    ct,out=sys.argv[1:]
    torch.set_num_threads(2)
    api.totalsegmentator(ct,out,task="lung_vessels",device="cpu",nr_thr_resamp=1,nr_thr_saving=1,quiet=True)
    if not (Path(out)/"lung_airways.nii.gz").is_file(): raise ValueError("Airway output missing")

if __name__=="__main__": main()
