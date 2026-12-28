"""Manufactured review fixture: no patient geometry or clinical claims."""
import gzip
import struct
import tempfile
import unittest
from pathlib import Path
import numpy as np
import dt08_refinement as r
import dt08_hosted_refinement as h


def fixture(source,ct):
    shape=(96,96,64);a=np.eye(4);header=bytearray(352)
    struct.pack_into('<i',header,0,348);struct.pack_into('<8h',header,40,3,*shape,1,1,1,1)
    struct.pack_into('<h',header,254,1);header[123]=2;header[344:348]=b'n+1\0';struct.pack_into('<12f',header,280,*a[:3].ravel())
    source.mkdir(parents=True,exist_ok=True);ct.parent.mkdir(parents=True,exist_ok=True)
    temp=ct.with_suffix('.gz');r.write_native(temp,np.zeros(shape,np.uint8),header)
    with gzip.open(temp,'rb') as f:ct.write_bytes(f.read())
    temp.unlink();ct_sha=r.sha(ct)
    lab=np.zeros(shape,np.uint8)
    for i,(x,y,z) in enumerate(((4,4,4),(4,4,36),(36,4,4),(36,36,4),(36,4,36)),1):lab[x:x+24,y:y+24,z:z+24]=i
    def raster(name,data):p=source/name;p.parent.mkdir(parents=True,exist_ok=True);r.write_native(p,data,header)
    def j(name,d):p=source/name;p.parent.mkdir(parents=True,exist_ok=True);r.dump(p,d)
    raster(r.PATHS[0],lab);layers=[];network={};quality={n:{'state':'BLOCKED','reason':'MANUFACTURED'} for n in ('LLL','RLL')}
    for name,rel,y in zip(h.NETWORKS,r.PATHS[1:4],(10,12,14)):
        m=np.zeros(shape,np.uint8);m[8:24,y:y+12,8:20]=1
        raster(rel,m);points=[[9,y+2,10],[10,y+2,10],[16,y+2,10],[17,y+2,10]]
        network[name]={'nodes_ijk':points,'edges':[[0,1],[2,3]],'degrees':[1,1,1,1],'cycle_rank':0,'foreground_voxels':int(m.sum()),'seam_nodes':[False]*4}
        p,f,q=r.surface(m.astype(bool),a);layers.append((name,p,f));quality[name]={'faces':len(f)}
    atlas=source/h.SOURCE_GL;atlas.parent.mkdir(parents=True,exist_ok=True);atlas.write_bytes(h.glb(layers,h.frame(shape,a)))
    baseline,meta=r.territories(lab,a,network['airway']);raster(r.PATHS[4],baseline)
    j(r.PATHS[5],{'ct_sha256':ct_sha,'source_shape':list(shape),'voxel_to_ras_mm':a.tolist(),'networks':network});j(r.PATHS[6],{'ct_sha256':ct_sha,'territories':meta});j(r.PATHS[7],{'ct_sha256':ct_sha});j(r.PATHS[8],{'ct_sha256':ct_sha,'glb_units':'m','glb':'atlas.glb','model_from_ras_mm':h.frame(shape,a).tolist(),'layers':quality})
    receipt={'schema':'pulmo.hosted-anatomy/1','request':{'normalized_sha256':ct_sha},'assets':{name:h.receipt_meta(source/name) for name in h.SOURCE_PATHS}}
    j('anatomy-receipt.json',receipt);return receipt


class HostedRefinement(unittest.TestCase):
    def test_complete_source_bound_display_and_immutability(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'anatomy';ct=root/'source.nii';receipt=fixture(source,ct);digest=r.sha(source/'anatomy-receipt.json')
            q=h.run(source,ct,digest,root/'candidate')
            self.assertEqual(q['display']['state'],'DISPLAY_REVIEW_PENDING');self.assertEqual(set(q['display']['layers']),set(h.NETWORKS)|set(h.LOBES.values()))
            self.assertLessEqual(q['display']['triangles'],h.MAX_TRIANGLES);self.assertEqual(q['display']['native_network_source'],receipt['assets'][h.SOURCE_GL]);self.assertFalse(q['display']['native_geometry_replaced']);self.assertFalse(q['physiology_promotion_allowed'])
            self.assertEqual(r.sha(source/'anatomy-receipt.json'),digest);self.assertEqual({name:h.receipt_meta(source/name) for name in h.SOURCE_PATHS},receipt['assets'])
            self.assertEqual(q['candidate_artifacts'][h.DISPLAY_NAME],h.receipt_meta(root/'candidate'/h.DISPLAY_NAME));self.assertEqual(q['R3']['artery']['added_paths'],1)
            with self.assertRaises((ValueError,FileExistsError)):h.run(source,ct,digest,root/'candidate')
    def test_coarse_partition_and_frame(self):
        x=np.zeros((8,8,8),np.uint8);x[0:2,0:2,0:2]=1;x[2:4,0:2,0:2]=3
        a=np.diag([.5,.5,2.,1.]);y,b=h.coarse_labels(x,a,(2,2,2));self.assertEqual(y[0,0,0],1);self.assertEqual(y[1,0,0],3);self.assertTrue(np.allclose(b[:3,3],[.25,.25,1.]))
        x[0,0:2,0:2]=2;y,_=h.coarse_labels(x,a,(2,2,2));self.assertEqual(y[0,0,0],0) # exact tie remains unlabelled
    def test_tampered_native_glb_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);source=root/'anatomy';ct=root/'source.nii';receipt=fixture(source,ct);(source/h.SOURCE_GL).write_bytes(b'tampered')
            with self.assertRaisesRegex(ValueError,'receipt mismatch'):h.source_networks(source,{'native_shape':[96,96,64],'voxel_to_ras_mm':np.eye(4).tolist()},receipt)

if __name__=='__main__':unittest.main()
