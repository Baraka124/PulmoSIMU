"""CPU inference entrypoint. Model cache is immutable; config is case-local."""
import importlib.metadata as md
import hashlib
import json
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



def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def canonicalize_mask(ct, path):
    """Adapt trusted provider output metadata, never resample or edit labels."""
    import nibabel as nib
    import numpy as np
    path=Path(path)
    if path.is_symlink() or not path.is_file():
        raise ValueError("Provider mask unavailable")
    mask=nib.load(str(path))
    a,ac=ct.get_sform(coded=True)
    b,bc=mask.get_sform(coded=True)
    q,qc=mask.get_qform(coded=True)
    units=mask.header.get_xyzt_units()[0]
    def matches(frame):
        return frame is not None and np.isfinite(frame).all() and np.allclose(a,frame,atol=1e-4,rtol=0)
    if ac<=0 or ct.header.get_xyzt_units()[0]!="mm" or not matches(ct.affine):
        raise ValueError("Source frame not verified")
    if mask.shape!=ct.shape or len(mask.shape)!=3 or not matches(mask.affine):
        raise ValueError("Provider mask grid mismatch")
    if (not bc and not qc) or (bc and not matches(b)) or (qc and not matches(q)) or units not in ("mm","unknown"):
        raise ValueError("Provider mask frame ambiguous or conflicting")
    data=np.asarray(mask.dataobj)
    if not np.all((data==0)|(data==1)):
        raise ValueError("Provider mask must be binary")
    raw=digest(path)
    changed=not bc or units!="mm"
    if changed:
        tmp=path.with_name("."+path.name)
        image=nib.Nifti1Image(data.astype(np.uint8,copy=False),a)
        image.header.set_xyzt_units("mm")
        image.set_sform(a,code=int(ac))
        image.set_qform(None,code=0)
        nib.save(image,str(tmp))
        check=nib.load(str(tmp))
        if not np.array_equal(data,np.asarray(check.dataobj)) or not matches(check.get_sform()) or check.header.get_xyzt_units()[0]!="mm":
            raise ValueError("Canonical mask verification failed")
        tmp.replace(path)
    return {"state":"VERIFIED","raw_sha256":raw,"canonical_sha256":digest(path),
            "raw_spatial_units":units,"raw_sform_code":int(bc),"raw_qform_code":int(qc),
            "metadata_canonicalized":changed,"voxel_values_unchanged":True,
            "resampled":False}


def normalize_provider_masks(ct_path, out):
    import nibabel as nib
    ct=nib.load(str(ct_path)); root=Path(out)
    names=("lung_airways.nii.gz","lung_arteries.nii.gz","lung_veins.nii.gz","lung_airways_wall.nii.gz")
    records={}
    for name in names:
        path=root/name
        if not path.exists() and name!=names[0]:
            records[name]={"state":"UNAVAILABLE"}
            continue
        try:
            records[name]=canonicalize_mask(ct,path)
        except (ValueError,OSError):
            if name==names[0]:
                raise
            # Do not allow an invalid optional mask to reach downstream consumers.
            if path.is_file() or path.is_symlink():
                path.rename(root/("rejected-"+name))
            records[name]={"state":"REJECTED_FRAME_OR_LABELS"}
    (root/"provider-mask-frames.json").write_text(json.dumps({
        "schema":"pulmo.provider-mask-frames/1","ct_sha256":digest(ct_path),
        "masks":records},allow_nan=False)+"\n")


def smoke_frames(root):
    import nibabel as nib
    import numpy as np
    a=np.diag([0.543,0.543,2.,1.])
    data=np.zeros((8,8,8),dtype=np.uint8);data[2:6,2:6,2:6]=1
    ct=nib.Nifti1Image(data,a);ct.set_sform(a,code=1);ct.header.set_xyzt_units("mm")
    path=root/"frames.nii.gz"
    for mode in ("missing-units","qform-only","valid","conflict","no-coded-frame","nonbinary"):
        affine=a.copy()
        if mode=="conflict":affine[0,3]=5
        m=nib.Nifti1Image(data*2 if mode=="nonbinary" else data,affine)
        if mode!="missing-units":m.header.set_xyzt_units("mm")
        if mode=="qform-only":
            m.set_qform(a,code=1);m.set_sform(None,code=0)
        if mode=="no-coded-frame":
            m.set_qform(None,code=0);m.set_sform(None,code=0)
        nib.save(m,str(path))
        if mode in ("conflict","no-coded-frame","nonbinary"):
            try:canonicalize_mask(ct,path)
            except ValueError:continue
            raise RuntimeError("Invalid mask frame was accepted")
        record=canonicalize_mask(ct,path)
        result=nib.load(str(path))
        if not np.array_equal(result.dataobj,data) or record["metadata_canonicalized"]!=(mode!="valid"):
            raise RuntimeError("Mask frame test failed")
    print("PULMO_MODEL: PROVIDER_FRAME_CONTRACT_PASS",flush=True)

def smoke_test(torch):
    # Manufactured test image, no uploaded case or clinical data.
    import tempfile
    import numpy as np
    import nibabel as nib
    import totalsegmentator.nnunet as nnunet
    with tempfile.TemporaryDirectory(prefix="pulmo-smoke-") as tmp:
        root=Path(tmp)
        smoke_frames(root)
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
    normalize_provider_masks(ct,out)

if __name__=="__main__": main()

