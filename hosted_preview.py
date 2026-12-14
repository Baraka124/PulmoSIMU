"""Owner-scoped, source-verified CT overview; native voxel planes, not diagnosis."""
import base64
import hashlib
import json
import os
from pathlib import Path
import struct
import zlib
import numpy as np
import nibabel as nib
import hosted_workflow as w

def png(pixels):
    h,width=pixels.shape[:2]
    color_type=6 if pixels.ndim==3 and pixels.shape[2]==4 else 0
    def chunk(tag,data):
        return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data)&0xffffffff)
    raw=b"".join(b"\0"+row.tobytes() for row in pixels)
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">2I5B",width,h,8,color_type,0,0,0))+chunk(b"IDAT",zlib.compress(raw,4))+chunk(b"IEND",b"")

def build(case,receipt,expected,indices=None,mask_path=None,mask_meta=None,window_center=-600,window_width=1500):
    if type(window_center)!=int or type(window_width)!=int or not -2000<=window_center<=3000 or not 1<=window_width<=6000: raise ValueError("Invalid CT window")
    record=w.status(case)
    if record.get("normalized",{}).get("sha256")!=expected: raise ValueError("Normalized identity changed")
    # Verify the immutable published source volume, never the browser's filename.
    info=w.verify_output(case,case/"normalized",receipt)
    if info["sha256"]!=expected: raise ValueError("Normalized integrity mismatch")
    p=case/"normalized"/"source.nii"
    im=nib.load(str(p))
    if len(im.shape)!=3 or max(im.shape)>2048 or min(im.shape)<2: raise ValueError("Preview shape limit")
    if indices is not None and (len(indices)!=3 or any(type(v)!=int or not 0<=v<im.shape[i] for i,v in enumerate(indices))): raise ValueError('Slice indices out of range')
    mask=None
    if mask_path is not None:
        mask=nib.load(str(mask_path))
        if mask.shape!=im.shape or not np.allclose(mask.affine,im.affine,atol=1e-5,rtol=0): raise ValueError('Mask grid mismatch')
    lobar=bool(mask_meta and mask_meta.get("name")=="lung-model/lobes.nii.gz")
    palette=np.array([[0,0,0],[69,157,222],[49,205,192],[219,175,63],[222,115,91],[162,113,216]],dtype=np.uint8)
    planes=[]
    for axis in range(3):
        index=im.shape[axis]//2 if indices is None else indices[axis]
        sel=[slice(None)]*3;sel[axis]=index
        values=np.asarray(im.dataobj[tuple(sel)],dtype=np.float32)
        if not np.isfinite(values).all(): raise ValueError("Nonfinite CT")
        # Native grid indices, not mislabeled anatomical planes. Lung window.
        pixels=np.rint(np.clip((values-(window_center-window_width/2))/window_width,0,1)*255).astype(np.uint8).T[::-1].copy()
        axes=[i for i in range(3) if i!=axis]
        overlay={}
        if mask is not None:
            labels=np.asarray(mask.dataobj[tuple(sel)])
            if not np.isfinite(labels).all() or not np.all(np.isin(labels,np.arange(6 if lobar else 2))): raise ValueError("Invalid mask labels")
            rgba=np.zeros((*pixels.shape,4),dtype=np.uint8);rgba[:,:,:3]=pixels[:,:,None];rgba[:,:,3]=255
            display_labels=labels.T[::-1].astype(np.uint8);active=display_labels!=0
            colors=palette[display_labels[active]] if lobar else np.array([37,210,210])
            rgba[active,:3]=np.rint(.55*rgba[active,:3]+.45*colors).astype(np.uint8)
            pixel_area=float(np.linalg.norm(np.cross(im.affine[:3,axes[0]],im.affine[:3,axes[1]])))
            counts=[{"label":k,"voxels":int(np.count_nonzero(labels==k)),"area_mm2":float(np.count_nonzero(labels==k)*pixel_area)} for k in range(1,6 if lobar else 2)]
            overlay={"mask_png_base64":base64.b64encode(png(rgba)).decode("ascii"),"mask_slice_metrics":counts}
        planes.append({**overlay,"axis":axis,"index":index,"shape":list(values.shape),
                       "spacing_mm":[info["spacing_mm"][i] for i in axes],
                       "png_base64":base64.b64encode(png(pixels)).decode("ascii")})
    return {"schema":"pulmo.ct-preview/1","normalized_sha256":expected,"window_center_hu":window_center,
            "window_width_hu":window_width,"source_shape":list(im.shape),"mask_asset":mask_meta,"planes":planes,"clinical_navigation_allowed":False}
