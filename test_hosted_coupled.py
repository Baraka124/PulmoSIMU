"""Manufactured shared-grid preparation test; no patient inference or clinical claim."""
import tempfile
import unittest
from pathlib import Path
import sys
import numpy as np
import nibabel as nib
sys.path.insert(0,str(Path(__file__).resolve().parent/"experimental"/"anatomy"))
import hosted_coupled as c
from computational_assets import file_hash

class Coupled(unittest.TestCase):
    def test_shared_native_roi_and_material_handoff(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);parent=root/"anatomy";parent.mkdir();(root/"normalized").mkdir();wall=parent/"regions"/"airway-wall";wall.mkdir(parents=True)
            a=np.eye(4);shape=(8,8,8);f=np.zeros(shape,np.uint8);s=f.copy();f[2:5,2:5,1:7]=1;s[5:7,2:5,1:7]=1
            ct=root/"normalized"/"source.nii";fm=parent/"airway.nii.gz";sm=wall/"mask.nii.gz"
            for path,data in ((ct,np.full(shape,-700,np.int16)),(fm,f),(sm,s)):
                im=nib.Nifti1Image(data,a);im.header.set_xyzt_units("mm");im.set_sform(a,code=1);im.set_qform(None,code=0);nib.save(im,str(path))
            (parent/"anatomy-receipt.json").write_text("{}")
            cfg={"roi_ijk":[[0,8],[0,8],[0,8]],"normalized_sha256":file_hash(ct),"airway_mask_sha256":file_hash(fm),"wall_mask_sha256":file_hash(sm),"operator_wall_candidate_attested":True}
            out=root/"prepared";meta=c.prepare(parent,out,cfg)
            self.assertEqual(meta["interface_state"],"INTERFACE_REVIEW_REQUIRED")
            self.assertEqual(meta["reference_voxel_overlap"],0)
            self.assertGreater(meta["domains"]["solid"]["tetrahedra"],0)
            import json
            nodes=np.asarray(json.loads((out/"solid"/"node-index.json").read_text())["nodes_ras_mm"])
            supports=np.flatnonzero(np.isclose(nodes[:,0],nodes[:,0].max())).tolist()
            config={"mesh_asset":"volume-mesh.npz","mesh_sha256":meta["domains"]["solid"]["mesh_sha256"],"young_modulus_Pa":10000.,"poisson_ratio":.3,
                    "constraints":[{"node_id":i,"component":k,"displacement_mm":0.} for i in supports for k in range(3)],
                    "tractions":[],"body_force_N_m3":[1.,0.,0.],"operator_material_and_boundary_attested":True}
            result=c.execute("linear_solid",out,root/"elastic",config)
            self.assertEqual(result["preparation_sha256"],file_hash(out/"coupled-preparation.json"))
            self.assertFalse(result["clinical_navigation_allowed"])
            from hosted_science import summarize_fields
            summarize_fields(root/"elastic","linear_solid")
            fields=json.loads((root/"elastic"/"field-review.json").read_text())
            self.assertEqual(fields["fields"][0]["unit"],"mm")
            self.assertEqual(fields["source_sha256"],file_hash(root/"elastic"/"elastic-fields.npz"))
            with self.assertRaises(ValueError): c.prepare(parent,root/"rejected",{**cfg,"wall_mask_sha256":"f"*64})

if __name__=="__main__": unittest.main()
