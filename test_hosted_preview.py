import base64
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import nibabel as nib
import hosted_preview as p

class Preview(unittest.TestCase):
    def test_native_plane_preview(self):
        with tempfile.TemporaryDirectory() as d:
            case=Path(d); (case/"normalized").mkdir()
            ct=case/"normalized"/"source.nii"
            im=nib.Nifti1Image(np.arange(4*6*8,dtype=np.int16).reshape(4,6,8)-1000,np.diag([1,2,3,1]))
            nib.save(im,str(ct));digest=hashlib.sha256(ct.read_bytes()).hexdigest()
            info={"sha256":digest,"spacing_mm":[1.,2.,3.]}
            with patch.object(p.w,"status",return_value={"normalized":info}),patch.object(p.w,"verify_output",return_value=info):
                result=p.build(case,{},digest)
                self.assertEqual(result["normalized_sha256"],digest)
                self.assertEqual([x["shape"] for x in result["planes"]],[[6,8],[4,8],[4,6]])
                for item in result["planes"]:
                    self.assertTrue(base64.b64decode(item["png_base64"]).startswith(b"\x89PNG\r\n\x1a\n"))
                self.assertEqual([x["index"] for x in p.build(case,{},digest,[1,2,3])["planes"]],[1,2,3])
                with self.assertRaises(ValueError): p.build(case,{},digest,[4,2,3])
                mask=case/"mask.nii.gz";nib.save(nib.Nifti1Image(np.ones(im.shape,dtype=np.uint8),im.affine),str(mask))
                overlay=p.build(case,{},digest,[1,2,3],mask,{"asset_id":"test"})
                self.assertTrue(all(x.get("mask_png_base64") for x in overlay["planes"]))
                lobes=case/"lobes.nii.gz";nib.save(nib.Nifti1Image(np.full(im.shape,5,dtype=np.uint8),im.affine),str(lobes))
                result=p.build(case,{},digest,[1,2,3],lobes,{"name":"lung-model/lobes.nii.gz"},40,350)
                self.assertEqual(result["window_center_hu"],40)
                self.assertEqual(result["window_width_hu"],350)
                self.assertEqual(result["planes"][0]["mask_slice_metrics"][4]["area_mm2"],288.)
                with self.assertRaises(ValueError): p.build(case,{},digest,window_width=0)
                with self.assertRaises(ValueError): p.build(case,{},"0"*64)

if __name__=="__main__": unittest.main()
