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


MODEL_TASKS=((297,"nnUNetTrainer_4000epochs_NoMirroring",3.0),
             (117,"nnUNetTrainerSkeletonRecall",0.703125))


def configure_weight_paths():
    # nnU-Net v2.6.2 snapshots these variables on first import.
    from hosted_model import WEIGHTS
    results=WEIGHTS/"nnunet"/"results"
    if not results.is_dir():
        raise RuntimeError("Provisioned nnU-Net results directory unavailable")
    for name in ("TOTALSEG_WEIGHTS_PATH","nnUNet_raw","nnUNet_preprocessed","nnUNet_results"):
        os.environ[name]=str(results)


def verify_checkpoints():
    from nnunetv2.utilities.file_path_utilities import get_output_folder
    for dataset,trainer,_ in MODEL_TASKS:
        folder=Path(get_output_folder(dataset,trainer,"nnUNetPlans","3d_fullres"))
        if not all((folder/name).is_file() for name in
                   ("plans.json","dataset.json","fold_0/checkpoint_final.pth")):
            raise RuntimeError("Provisioned model folder incomplete")
    print("PULMO_MODEL: PROVIDER_CHECKPOINTS_RESOLVED",flush=True)


def smoke_test(torch):
    # Manufactured test image, no uploaded case or clinical data.
    import tempfile
    import numpy as np
    import nibabel as nib
    import totalsegmentator.nnunet as nnunet
    with tempfile.TemporaryDirectory(prefix="pulmo-smoke-") as tmp:
        root=Path(tmp)
        for dataset,trainer,spacing in MODEL_TASKS:
            src=root/f"input-{dataset}"
            dest=root/f"output-{dataset}"
            src.mkdir()
            dest.mkdir()
            data=np.full((32,32,32),-1000,dtype=np.int16)
            data[4:28,4:28,4:28]=-700
            data[12:20,12:20,8:24]=50
            affine=np.diag([spacing,spacing,spacing,1.0])
            nib.save(nib.Nifti1Image(data,affine),src/"s01_0000.nii.gz")
            nnunet.nnUNetv2_predict(str(src),str(dest),dataset,trainer=trainer,
                folds=[0],device=torch.device("cpu"),num_threads_preprocessing=1,
                num_threads_nifti_save=1,quiet=True)
            result=nib.load(dest/"s01.nii.gz")
            if result.shape!=data.shape or not np.allclose(result.affine,affine,atol=1e-4):
                raise RuntimeError("Manufactured inference grid mismatch")
            print(f"PULMO_MODEL: MANUFACTURED_INFERENCE_PASS dataset={dataset}",flush=True)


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
    configure_weight_paths()
    if sys.argv[1:]==["--probe"]:
        probe()
        import torch
        import totalsegmentator.python_api
        use_sequential_prediction(torch)
        verify_checkpoints()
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
    verify_checkpoints()
    if sys.argv[1:]==["--smoke"]:
        smoke_test(torch)
        return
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

