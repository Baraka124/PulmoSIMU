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
    h,width=pixels.shape
    def chunk(tag,data):
        return struct.pack(">I",len(data))+tag+data+struct.pack(">I",zlib.crc32(tag+data)&0xffffffff)
    raw=b"".join(b"\0"+row.tobytes() for row in pixels)
    return b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",struct.pack(">2I5B",width,h,8,0,0,0,0))+chunk(b"IDAT",zlib.compress(raw,4))+chunk(b"IEND",b"")

def build(case,receipt,expected):
    record=w.status(case)
    if record.get("normalized",{}).get("sha256")!=expected: raise ValueError("Normalized identity changed")
    # Verify the immutable published source volume, never the browser's filename.
    info=w.verify_output(case,case/"normalized",receipt)
    if info["sha256"]!=expected: raise ValueError("Normalized integrity mismatch")
    p=case/"normalized"/"source.nii"
    im=nib.load(str(p))
    if len(im.shape)!=3 or max(im.shape)>2048 or min(im.shape)<2: raise ValueError("Preview shape limit")
    planes=[]
    for axis in range(3):
        index=im.shape[axis]//2
        sel=[slice(None)]*3;sel[axis]=index
        values=np.asarray(im.dataobj[tuple(sel)],dtype=np.float32)
        if not np.isfinite(values).all(): raise ValueError("Nonfinite CT")
        # Native grid indices, not mislabeled anatomical planes. Lung window.
        pixels=np.rint(np.clip((values+1350.)/1500.,0,1)*255).astype(np.uint8).T[::-1].copy()
        axes=[i for i in range(3) if i!=axis]
        planes.append({"axis":axis,"index":index,"shape":list(values.shape),
                       "spacing_mm":[info["spacing_mm"][i] for i in axes],
                       "png_base64":base64.b64encode(png(pixels)).decode("ascii")})
    return {"schema":"pulmo.ct-preview/1","normalized_sha256":expected,"window_center_hu":-600,
            "window_width_hu":1500,"planes":planes,"clinical_navigation_allowed":False}
