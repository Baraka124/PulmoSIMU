import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import nibabel as nib
from mesh_refinement import family
from thoracic_geometry import analyze
from numerical_domain_workflow import run as domain
from thoracic_geometry_workflow import run as thoracic

class RefinementTests(unittest.TestCase):
    def test_rotated_anisotropic_domain(self):
        m=np.zeros((5,5,5),dtype=np.uint8);m[1:3,2,2]=1
        a=np.array([[0.,-2.,0.,12.],[1.,0.,0.,-5.],[0.,0.,3.,2.],[0.,0.,0.,1.]])
        levels=family(m,a,factors=(1,2,4))
        self.assertEqual([len(x["tetrahedra"]) for x in levels],[12,96,768])
        for level in levels:
            self.assertAlmostEqual(level["quality"]["volume_mm3"],12)
            self.assertTrue(level["quality"]["candidate_domain_topology_ok"])
            np.testing.assert_allclose(level["nodes"].min(axis=0),levels[0]["nodes"].min(axis=0))
            np.testing.assert_allclose(level["nodes"].max(axis=0),levels[0]["nodes"].max(axis=0))
            self.assertAlmostEqual(level["maximum_element_edge_mm"]*level["factor"],np.sqrt(14))
    def test_budget_and_factors(self):
        m=np.ones((10,10,10),dtype=np.uint8)
        with self.assertRaisesRegex(ValueError,"budget"):family(m,np.eye(4),factors=(1,4))
        with self.assertRaises(ValueError):family(m,np.eye(4),factors=(2,1))

class ThoracicTests(unittest.TestCase):
    def test_overlap_and_containment(self):
        shape=(6,6,6);m=np.zeros(shape,dtype=np.uint8);n=m.copy();l=m.copy()
        m[1:3,2,2]=1;n[2:4,2,2]=1;l[1:3,2,2]=1
        roi=[0,6,0,6,0,6]
        r=analyze({"RUL":{"mask":m,"roi":roi},"RML":{"mask":n,"roi":roi},"lung":{"mask":l,"roi":roi}},np.diag([2.,1.,1.,1.]))
        pairs={tuple(x["structures"]):x for x in r["pairwise_geometry"]}
        self.assertEqual(pairs[("RML","RUL")]["review"],"OVERLAP_REVIEW_REQUIRED")
        self.assertAlmostEqual(pairs[("RML","RUL")]["intersection_ml"],.002)
        self.assertEqual(pairs[("RML","lung")]["review"],"CONTAINMENT_REVIEW_REQUIRED")
        self.assertAlmostEqual(pairs[("RML","lung")]["lobe_outside_lung_ml"],.002)
    def test_partial_coverage(self):
        m=np.zeros((8,8,8),dtype=np.uint8);n=m.copy()
        m[1,2,2]=1;n[5,2,2]=1
        r=analyze({"RUL":{"mask":m,"roi":[0,4,0,8,0,8]},"RML":{"mask":n,"roi":[4,8,0,8,0,8]}},np.eye(4))
        p=r["pairwise_geometry"][0]
        self.assertEqual(p["review"],"NO_COMMON_ROI")
        self.assertIsNone(p["intersection_ml"])
        self.assertIsNone(p["center_distance_min_mm"])
    def test_physical_distance(self):
        m=np.zeros((6,6,6),dtype=np.uint8);n=m.copy();m[1,2,2]=1;n[3,2,2]=1
        roi=[0,6,0,6,0,6]
        r=analyze({"airway_lumen":{"mask":m,"roi":roi},"pulmonary_artery":{"mask":n,"roi":roi}},np.diag([2.,1.,1.,1.]))
        self.assertEqual(r["pairwise_geometry"][0]["center_distance_min_mm"],4)
        self.assertEqual(r["pairwise_geometry"][0]["intersection_ml"],0)

class PackageTests(unittest.TestCase):
    def test_both_workflows(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);m=np.zeros((6,6,6),dtype=np.uint8);m[2:4,2:4,2:4]=1
            n=np.zeros_like(m);n[4,2,2]=1
            def write(name,data):
                im=nib.Nifti1Image(data,np.eye(4));im.header.set_xyzt_units("mm");im.set_sform(np.eye(4),code=1)
                nib.save(im,str(p/name))
            write("ct.nii",np.zeros(m.shape,dtype=np.int16));write("m.nii",m);write("n.nii",n)
            q=domain(p/"ct.nii",p/"m.nii",p/"domain",structure="airway_lumen",refinement_factors=[1,2])
            self.assertEqual(len(q["refinement_family"]),2)
            self.assertIn("volume-mesh-refinement-2.npz",q["assets"])
            roi=[0,6,0,6,0,6]
            q=thoracic(p/"ct.nii",{"airway_lumen":{"mask_path":str(p/"m.nii"),"roi":roi},"pulmonary_artery":{"mask_path":str(p/"n.nii"),"roi":roi}},p/"thoracic")
            self.assertEqual(q["pair_count"],1)
            r=json.loads((p/"thoracic"/"thoracic-relationships.json").read_text())
            self.assertEqual(r["pairwise_geometry"][0]["center_distance_min_mm"],1)
            self.assertFalse(q["clinical_navigation_allowed"])
