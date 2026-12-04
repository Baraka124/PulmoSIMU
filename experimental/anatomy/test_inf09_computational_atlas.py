import struct
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from atlas_territories import lobe_geometry,territories,PAIRS
from atlas_networks import network,proximity
from atlas_mesh import glb,frame,stl

class Atlas(unittest.TestCase):
    def setUp(self):
        self.a=np.diag([2.,3.,4.,1.])
        self.lab=np.zeros((10,8,6),dtype=np.uint8)
        self.lab[1:5,1:5,1:5]=1;self.lab[5:9,1:5,1:5]=2
    def test_exact_interfaces_and_volume(self):
        mask,q=lobe_geometry(self.lab,self.a)
        i=PAIRS.index((1,2));row=q["interfaces"][i]
        self.assertEqual(row["face_counts"],[16,0,0])
        self.assertEqual(row["area_mm2"],192.)
        self.assertEqual(np.count_nonzero(mask & (1<<i)),32)
        self.assertAlmostEqual(q["lobes"]["LUL"]["volume_ml"],1.536)
        self.assertEqual(q["cross_bilateral_contacts"],0)
    def test_territories_never_cross_label_or_seam(self):
        graph={"nodes_ijk":[[2,2,2],[2,4,2],[7,2,2]],"degrees":[1,1,1],"seam_nodes":[False,False,True]}
        m,q=territories(self.lab,self.a,graph)
        self.assertEqual(q["state"],"ESTIMATED_REVIEW_PENDING")
        self.assertEqual(len(q["seeds"]),2)
        self.assertTrue(np.all(m[self.lab!=1]==0))
        self.assertTrue(np.all(m[:,3,:]==0)) # equal nearest distances
        self.assertEqual(q["assigned_voxels"],int(np.count_nonzero(m)))
        self.assertEqual(q["assigned_voxels"]+q["unassigned_voxels"],128)
    def test_absent_graph_is_unassigned(self):
        m,q=territories(self.lab,self.a,None)
        self.assertFalse(m.any());self.assertEqual(q["state"],"NO_AIRWAY_GRAPH")
    def test_no_invented_tile_connections(self):
        mask=np.zeros((12,4,4),np.uint8);mask[:,1:3,1:3]=1
        def b(m,a):
            p=np.argwhere(m)[[0,-1]]
            xyz=p@a[:3,:3].T+a[:3,3]
            return {"nodes_voxel_ijk":p.tolist(),"nodes_ras_mm":xyz.tolist(),"edges":[[0,1]],"node_EDT_radius_mm":[1.,1.],"node_degree":[1,1],
                "branches":[{"voxel_node_ids":[0,1],"length_mm":float(np.linalg.norm(xyz[1]-xyz[0])),"minimum_EDT_radius_mm":1.,"mean_EDT_radius_mm":1.,"closed":False}],
                "cycle_rank":0,"graph_components":[{}],"mask_components_6":1,"mask_components_without_skeleton":[]}
        with patch("atlas_networks.MAX_TILE_VOXELS",54):
            r=network(mask,np.eye(4),builder=b)
        self.assertEqual(r["state"],"PARTIAL_OR_PARTITIONED")
        self.assertGreater(len(r["tiles"]),1)
        self.assertEqual(len(r["edges"]),len(r["tiles"]))
        self.assertFalse(r["tile_seams_connected"])
        self.assertTrue(any(r["seam_nodes"]))
    def test_proximity_same_lobe_no_connectivity(self):
        a={"nodes_ijk":[[1,1,1],[2,2,2]],"nodes_ras_mm":[[0.,0.,0.],[10.,0.,0.]],"node_lobes":[1,2]}
        v={"nodes_ijk":[[1,1,1],[2,2,2]],"nodes_ras_mm":[[.1,0.,0.],[3.,0.,0.]],"node_lobes":[2,1]}
        links,s=proximity({"airway":a,"artery":v})
        self.assertEqual(len(links),2)
        self.assertEqual(links[0]["vascular_node"],1)
        self.assertEqual(links[0]["distance_mm"],3.)
        self.assertTrue(all(l["kind"]=="PROXIMITY_ONLY" for l in links))
    def test_metric_glb_and_stl(self):
        p=np.array([[0.,0.,0.],[1.,0.,0.],[0.,1.,0.],[0.,0.,1.]])
        f=np.array([[0,2,1],[0,1,3],[0,3,2],[1,2,3]],np.int32)
        t=frame(self.lab.shape,self.a)
        x=glb([("airway",p,f),("artery",p+2,f)],t)
        self.assertEqual(x[:4],b"glTF")
        length=struct.unpack_from("<I",x,12)[0]
        doc=json.loads(x[20:20+length])
        self.assertEqual([n["name"] for n in doc["nodes"]],["airway","artery"])
        self.assertEqual(doc["accessors"][0]["count"],4)
        np.testing.assert_allclose(np.linalg.inv(t)@t,np.eye(4),atol=1e-12)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"surface.stl";stl(path,p,f)
            self.assertEqual(path.stat().st_size,84+50*4)
            self.assertEqual(struct.unpack_from("<I",path.read_bytes(),80)[0],4)

if __name__=="__main__":unittest.main()
