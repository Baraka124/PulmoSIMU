import unittest
import numpy as np
from r6_morphometry import lobar_metrics,network_metrics

class Morphometry(unittest.TestCase):
    def test_anisotropic_lobe(self):
        m=np.zeros((5,5,5),np.uint8);m[:2,:2,:2]=1;m[4,4,4]=1
        a=np.diag([1.,2.,3.,1.])
        q=lobar_metrics(m,a,{},{"layers":{"LUL":{"signed_volume_mm3":54.,"surface_area_mm2":100.}}})["lobes"]["LUL"]
        self.assertAlmostEqual(q["volume_ml"],.054)
        self.assertEqual(q["components_6"],2)
        self.assertAlmostEqual(q["largest_component_fraction"],8/9)
        self.assertAlmostEqual(q["native_slice_profiles"][0]["peak_area_mm2"],24)
        self.assertAlmostEqual(q["mesh_mask_volume_difference_fraction"],0)
    def test_partitioned_graph(self):
        g={"state":"PARTIAL_OR_PARTITIONED","nodes_ras_mm":[[0,0,0],[1,0,0],[1,1,0],[8,0,0]],
           "edges":[[0,1],[1,2]],"degrees":[1,2,1,0],"seam_nodes":[False,False,False,True],
           "foreground_voxels":10,"skeletonized_input_voxels":8,
           "branches":[{"nodes":[0,1,2],"length_mm":2.,"minimum_EDT_radius_mm":.5,"closed":False,"seam_contact":False},
                       {"nodes":[2,3],"length_mm":8.,"minimum_EDT_radius_mm":.2,"seam_contact":True}]}
        q=network_metrics(g)
        self.assertEqual(q["graph_components"],2)
        self.assertEqual(q["largest_component_node_fraction"],.75)
        self.assertEqual(q["nonseam_terminal_nodes"],2)
        self.assertAlmostEqual(q["branch_path_to_chord_ratio"]["median"],np.sqrt(2))
        self.assertEqual(q["closed_seam_or_zero_chord_excluded"],1)
        self.assertFalse(q["continuity_certified"])
    def test_missing(self):
        self.assertEqual(lobar_metrics(None,None,{},{} )["state"],"SOURCE_UNAVAILABLE")
        self.assertEqual(network_metrics(None)["state"],"SOURCE_UNAVAILABLE")
