import gzip
import json
from pathlib import Path
import struct
import tempfile
import unittest
import numpy as np
import dt08_refinement as r

class RefinementTests(unittest.TestCase):
    def test_bilateral_quarantines_only_contact_and_preserves_input(self):
        x=np.zeros((30,30,30),np.uint8)
        x[2:12,2:12,2:12]=1;x[12:22,2:12,2:12]=3
        x[14:17,14:17,14:17]=2;x[18:21,14:17,14:17]=4;x[22:25,14:17,14:17]=5
        old=x.copy();y,u,q=r.bilateral(x,np.eye(4))
        self.assertEqual(q['original_contact_faces'],100);self.assertEqual(q['candidate_contact_faces'],0)
        self.assertEqual(u.sum(),200);self.assertTrue(np.array_equal(x,old));self.assertTrue(np.all(y[u==0]==x[u==0]));self.assertEqual(q['state'],'BLOCKED')  # 10% loss cannot pass

    def test_small_contact_accepted(self):
        x=np.zeros((32,32,32),np.uint8);x[1:11,1:11,1:11]=1;x[12:22,1:11,1:11]=3;x[11,5,5]=1
        x[1:4,15:18,1:4]=2;x[6:9,15:18,1:4]=4;x[11:14,15:18,1:4]=5
        y,u,q=r.bilateral(x,np.eye(4));self.assertEqual(q['state'],'CANDIDATE_REVIEW_PENDING');self.assertEqual(u.sum(),2)

    def test_mesh_closed_oriented_and_bounded(self):
        mask=np.zeros((30,30,30),bool);mask[3:27,3:27,3:27]=True
        a=np.diag([-.6,.6,2.,1.]);p,f,q=r.surface(mask,a)
        self.assertEqual(q['state'],'CANDIDATE_REVIEW_PENDING');self.assertEqual(q['boundary_edges'],0);self.assertEqual(q['nonmanifold_edges'],0);self.assertEqual(q['inconsistent_orientation_edges'],0);self.assertGreater(q['mesh_volume_ml'],0)
        self.assertLess(abs(q['relative_volume_error']),.02);self.assertTrue(np.isfinite(p).all());self.assertEqual(len(f),q['faces'])

    def test_mesh_rejects_acquisition_boundary(self):
        m=np.zeros((5,5,5),bool);m[:2,1:3,1:3]=True
        with self.assertRaisesRegex(ValueError,'boundary'):r.surface(m,np.eye(4))

    def test_path_never_crosses_background(self):
        m=np.zeros((10,10,10),bool);m[1:8,5,5]=True
        path,d=r.bounded_path(m,(1,5,5),(7,5,5),np.ones(3));self.assertEqual(d,6);self.assertTrue(all(m[t] for t in path))
        m[4,5,5]=False;self.assertIsNone(r.bounded_path(m,(1,5,5),(7,5,5),np.ones(3)))

    def test_path_cap_physical_distance(self):
        m=np.ones((10,10,10),bool);self.assertIsNone(r.bounded_path(m,(2,2,1),(2,2,6),np.array([.5,.5,2.])))

    def test_graph_join_is_source_only_and_preserves_other_components(self):
        m=np.zeros((12,12,12),bool);m[1:8,4,4]=True;m[1:3,8,4]=True
        g={'nodes_ijk':[[1,4,4],[2,4,4],[6,4,4],[7,4,4],[1,8,4],[2,8,4]],'edges':[[0,1],[2,3],[4,5]],'degrees':[1]*6,'cycle_rank':0}
        links,roots,deg,q=r.connect(m,g,np.eye(4));self.assertEqual(q['before']['components'],3);self.assertEqual(q['after']['components'],2);self.assertEqual(len(links),1);self.assertTrue(all(m[tuple(t)] for t in links[0]['path_ijk']));self.assertNotEqual(roots[0],roots[4]);self.assertEqual(q['candidate_cycle_rank'],0)
        m[4,4,4]=False;links,_,_,q=r.connect(m,g,np.eye(4));self.assertEqual(len(links),0);self.assertEqual(q['after']['components'],3)

    def test_long_path_requires_explicit_distinct_tiles(self):
        m=np.zeros((240,5,5),bool);m[1:234,2,2]=True
        points=[[i,2,2] for i in range(1,111)]+[[i,2,2] for i in range(124,234)]
        edges=[[i,i+1] for i in range(109)]+[[i,i+1] for i in range(110,219)]
        degrees=[1]+[2]*108+[1,1]+[2]*108+[1]
        g={'nodes_ijk':points,'edges':edges,'degrees':degrees,'cycle_rank':0,'tiles':[{'bounds_ijk':[[0,120],[0,5],[0,5]]},{'bounds_ijk':[[120,240],[0,5],[0,5]]}]}
        links,_,_,q=r.connect(m,g,np.eye(4));self.assertEqual(q['cross_tile_paths'],1);self.assertEqual(q['after']['components'],1);self.assertEqual(links[0]['length_mm'],14.)
        self.assertTrue(all(m[tuple(t)] for t in links[0]['path_ijk']))
        g.pop('tiles');links,_,_,q=r.connect(m,g,np.eye(4));self.assertEqual(links,[]);self.assertEqual(q['after']['components'],2)

    def test_territories_excludes_fragment_and_never_crosses_lobes(self):
        labels=np.zeros((12,12,12),np.uint8);labels[1:10,1:10,1:5]=1;labels[1:10,1:10,5:10]=2
        g={'nodes_ijk':[[2,2,2],[3,2,2],[4,2,2],[6,2,2],[7,2,2]],'degrees':[1,2,1,1,1],'seam_nodes':[False]*5}
        baseline,meta=r.territories(labels,np.eye(4),g)
        y,q,a=r.region_candidate(labels,np.eye(4),g,np.array([0,0,0,3,3]),np.array([1,2,1,1,1]),baseline,meta)
        self.assertEqual(a['candidate_seed_count'],2);self.assertTrue(np.all(y[labels!=1]==0));self.assertEqual(a['ambiguity_margin_mm'],2.);self.assertEqual(a['max_distance_mm'],80.)

    def test_receipt_mismatch_fails_before_loading_ct(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp);(p/'anatomy-receipt.json').write_text('{}');
            with self.assertRaisesRegex(ValueError,'Receipt hash'):r.verify(p,p/'absent','bad')

    def test_native_round_trip_and_reject_payload(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'mask.nii.gz';h=bytearray(352);struct.pack_into('<i',h,0,348);struct.pack_into('<8h',h,40,3,3,4,5,1,1,1,1);struct.pack_into('<h',h,254,1);h[123]=2;h[344:348]=b'n+1\0';struct.pack_into('<12f',h,280,*np.eye(4)[:3].ravel())
            x=np.arange(60,dtype=np.uint16).reshape(3,4,5);r.write_native(p,x,h);y,a,_=r.native(p);self.assertTrue(np.array_equal(x,y));self.assertTrue(np.array_equal(a,np.eye(4)))
            with gzip.open(p,'rb') as f:raw=f.read()
            with gzip.open(p,'wb') as f:f.write(raw[:-1])
            with self.assertRaisesRegex(ValueError,'payload'):r.native(p)

if __name__=='__main__':unittest.main()
