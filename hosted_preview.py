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

def build(case,receipt,expected,indices=None,mask_path=None,mask_meta=None):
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
    planes=[]
    for axis in range(3):
        index=im.shape[axis]//2 if indices is None else indices[axis]
        sel=[slice(None)]*3;sel[axis]=index
        values=np.asarray(im.dataobj[tuple(sel)],dtype=np.float32)
        if not np.isfinite(values).all(): raise ValueError("Nonfinite CT")
        # Native grid indices, not mislabeled anatomical planes. Lung window.
        pixels=np.rint(np.clip((values+1350.)/1500.,0,1)*255).astype(np.uint8).T[::-1].copy()
        axes=[i for i in range(3) if i!=axis]
        overlay={}
        if mask is not None:
            labels=np.asarray(mask.dataobj[tuple(sel)])
            if not np.all((labels==0)|(labels==1)): raise ValueError("Nonbinary mask slice")
            rgba=np.zeros((*pixels.shape,4),dtype=np.uint8);rgba[:,:,:3]=pixels[:,:,None];rgba[:,:,3]=255
            active=labels.T[::-1].astype(bool);rgba[active,:3]=np.rint(.55*rgba[active,:3]+.45*np.array([37,210,210])).astype(np.uint8)
            overlay={"mask_png_base64":base64.b64encode(png(rgba)).decode("ascii")}
        planes.append({**overlay,"axis":axis,"index":index,"shape":list(values.shape),
                       "spacing_mm":[info["spacing_mm"][i] for i in axes],
                       "png_base64":base64.b64encode(png(pixels)).decode("ascii")})
    return {"schema":"pulmo.ct-preview/1","normalized_sha256":expected,"window_center_hu":-600,
            "window_width_hu":1500,"source_shape":list(im.shape),"mask_asset":mask_meta,"planes":planes,"clinical_navigation_allowed":False}
