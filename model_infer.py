"""CPU inference entrypoint. Model cache is immutable; config is case-local."""
import importlib.metadata as md
import os
from pathlib import Path
import sys
from hosted_isolation import install,probe

# Defense in depth only. Native code is not contained by Python audit hooks.
def audit(event,args):
    if event in ("socket.getaddrinfo","socket.gethostbyname","socket.gethostbyaddr","socket.getnameinfo"):
        raise PermissionError("Inference DNS prohibited")
    if event=="socket.__new__" and args[1] not in (1,):
        raise PermissionError("Inference network socket prohibited")


def use_sequential_prediction(torch):
    # A single hosted case does not need nnU-Net's multiprocessing queues.
    # Keep model selection, preprocessing, logits and export in the pinned provider.
    import totalsegmentator.nnunet as nnunet
    base=nnunet.nnUNetPredictor
    if not callable(getattr(base,"predict_from_files_sequential",None)):
        raise RuntimeError("Sequential predictor unavailable")

    class SequentialPredictor(base):
        def predict_from_files(self, list_of_lists_or_source_folder,
                               output_folder_or_list_of_truncated_output_files,
                               save_probabilities=False, overwrite=True,
                               num_processes_preprocessing=1,
                               num_processes_segmentation_export=1,
                               folder_with_segs_from_prev_stage=None,
                               num_parts=1, part_id=0):
            if num_parts!=1 or part_id!=0:
                raise ValueError("Hosted inference requires a single partition")
            # TotalSegmentator's CPU path resets the thread count to host CPU count.
            torch.set_num_threads(2)
            return self.predict_from_files_sequential(
                list_of_lists_or_source_folder,
                output_folder_or_list_of_truncated_output_files,
                save_probabilities=save_probabilities,
                overwrite=overwrite,
                folder_with_segs_from_prev_stage=folder_with_segs_from_prev_stage)

    nnunet.nnUNetPredictor=SequentialPredictor


def main():
    install()
    if sys.argv[1:]==["--probe"]:
        probe()
        import torch
        import totalsegmentator.python_api
        use_sequential_prediction(torch)
        if torch.version.cuda is not None: raise RuntimeError("CPU only")
        print("PULMO_ISOLATION: PROVIDER_IMPORT_READY",flush=True)
        return
    sys.addaudithook(audit)
    if md.version("TotalSegmentator")!="2.13.0": raise RuntimeError("Wrong provider")
    import torch
    if torch.version.cuda is not None: raise RuntimeError("CPU only")
    import totalsegmentator.python_api as api
    use_sequential_prediction(torch)
    api.send_usage_stats=lambda *a,**k: None
    # Missing weights are fatal; never try an implicit download at runtime.
    api.download_pretrained_weights=lambda *a,**k: None
    torch.set_num_threads(2)
    if sys.argv[1:2]==["--lung-model"]:
        ct,out=sys.argv[2:]
        sys.path.insert(0,str(Path(__file__).resolve().parent/"experimental"/"anatomy"))
        from lung_model_evidence import PROVIDER_LABELS,provider_output
        from totalsegmentator.map_to_binary import class_map
        if any(class_map["total"].get(i)!=name for i,name in PROVIDER_LABELS.items()):
            raise ValueError("Wrong lung label contract")
        import nibabel as nib
        from pulmonary_mask_evidence import grid
        source=nib.load(ct);grid(source.dataobj,source.affine)
        # Dataset297 is already provisioned for lung_vessels cropping.
        # A separate fast pass avoids another weight download/crop pass.
        # Full provider result stays in memory; only five lung labels persist.
        seg=api.totalsegmentator(ct,None,task="total",fast=True,ml=True,device="cpu",
                                 nr_thr_resamp=1,nr_thr_saving=1,quiet=True)
        provider_output(seg,ct,out)
        return
    ct,out=sys.argv[1:]
    api.totalsegmentator(ct,out,task="lung_vessels",device="cpu",nr_thr_resamp=1,nr_thr_saving=1,quiet=True)
    if not (Path(out)/"lung_airways.nii.gz").is_file(): raise ValueError("Airway output missing")

if __name__=="__main__": main()

