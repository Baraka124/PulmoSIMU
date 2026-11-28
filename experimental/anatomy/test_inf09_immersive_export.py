import hashlib
import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import nibabel as nib
from computational_assets import file_hash
from immersive_field_export import run

class ImmersiveExportTests(unittest.TestCase):
    def test_scalar_export_source_identity(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);pkg=root/"experiment";pkg.mkdir()
            mask=root/"mask.nii";m=np.zeros((5,5,5),dtype=np.uint8);m[1:4,1:4,1:4]=1
            im=nib.Nifti1Image(m,np.eye(4));im.header.set_xyzt_units("mm");im.set_sform(np.eye(4),code=1);nib.save(im,str(mask))
            x=np.array([[1.,1.,1.],[2.,1.,1.],[3.,1.,1.]])
            f=pkg/"elastic-fields.npz";np.savez_compressed(f,nodes_RAS_mm=x,node_displacement_RAS_mm=np.array([[0.,0.,0.],[3.,4.,0.],[1.,0.,0.]]))
            (pkg/"elastic-experiment.json").write_text(json.dumps({"schema":"pulmo.linear-solid-experiment/1","structure":"RUL",
                "ct_sha256":"a"*64,"mask_sha256":file_hash(mask),"assets":{f.name:{"bytes":f.stat().st_size,"sha256":file_hash(f)}}}))
            r=run(pkg,mask,root/"field.json",mode="linear_solid",quantity="displacement")
            self.assertEqual(r["mask_raw_sha256"],hashlib.sha256(m.tobytes(order="F")).hexdigest())
            self.assertEqual(r["values"],[0.,5.,1.])
            self.assertEqual(r["range"],[0.,5.])
            self.assertEqual(r["positions_RAS_mm"],x.tolist())
            self.assertFalse(r["clinical_navigation_allowed"])
            with f.open("ab") as h:h.write(b"tamper")
            with self.assertRaisesRegex(ValueError,"integrity"):run(pkg,mask,root/"bad.json",mode="linear_solid",quantity="displacement")
