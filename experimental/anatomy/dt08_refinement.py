"""Independent DT.08.4-R1–R5 offline refinement. Never overwrites hosted inputs.
Candidate geometry/coverage only; no clinical or coupled-physiology promotion.
"""
import argparse
import gzip
import hashlib
import itertools
import json
import os
import struct
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from atlas_territories import LOBES, grid, lobe_geometry, territories
from atlas_networks import bounds
from atlas_mesh import glb, frame

PATHS = ('lung-model/lobes.nii.gz', 'airway.nii.gz', 'atlas/artery-mask.nii.gz',
         'atlas/vein-mask.nii.gz', 'atlas/terminal-territories.nii.gz',
         'atlas/network-graph.json', 'atlas/territories.json', 'atlas/quality.json',
         'atlas/surfaces/quality.json')
FACE_BUDGET = 2_500_000  # independent offline artifact, NOT hosted display budget
MAX_REMOVAL_FRACTION = .005
BRIDGE_MM = 8.0
SEAM_PATH_MM = 40.0  # separate offline source-continuity audit, not a physiological edge
STEPS = np.array([[1,0,0],[-1,0,0],[0,1,0],[0,-1,0],[0,0,1],[0,0,-1]])

def sha(path):
    with open(path, 'rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()

def read_json(path):
    return json.loads(path.read_text())

def verify(source, ct, receipt_hash):
    receipt_path = source/'anatomy-receipt.json'
    if sha(receipt_path) != receipt_hash: raise ValueError('Receipt hash mismatch')
    r = read_json(receipt_path)
    if r['schema'] != 'pulmo.hosted-anatomy/1': raise ValueError('Unknown receipt schema')
    if sha(ct) != r['request']['normalized_sha256']: raise ValueError('Normalized CT hash mismatch')
    for name in PATHS:
        p = source/name; expected = r['assets'][name]
        if p.stat().st_size != expected['bytes'] or sha(p) != expected['sha256']:
            raise ValueError('Artifact verification failed: '+name)
    return r

def native(path, *, header_only=False):
    """Strict little-endian, 3D, sform millimetre NIfTI-1 subset used by hosted exports."""
    with (gzip.open(path, 'rb') if str(path).endswith('.gz') else open(path,'rb')) as f:
        h=f.read(352)
        if len(h)!=352 or struct.unpack_from('<i',h)[0]!=348 or h[344:348]!=b'n+1\0': raise ValueError('Unsupported NIfTI')
        dim=struct.unpack_from('<8h',h,40); shape=dim[1:4]
        if dim[0]!=3 or any(v!=1 for v in dim[4:]) or struct.unpack_from('<h',h,254)[0]<=0 or h[123]&7!=2: raise ValueError('Explicit 3D mm sform required')
        dt,bits=struct.unpack_from('<hh',h,70); dtype={2:'u1',512:'<u2',4:'<i2',16:'<f4'}.get(dt)
        if dtype is None or bits!=8*np.dtype(dtype).itemsize: raise ValueError('Unsupported datatype')
        offset,slope,intercept=struct.unpack_from('<fff',h,108)
        if offset!=352 or slope!=1 or (not header_only and intercept!=0): raise ValueError('Unsupported offset or scaling')
        a=np.eye(4);a[:3]=np.array(struct.unpack_from('<12f',h,280)).reshape(3,4);grid(shape,a)
        if header_only: return shape,a,h
        size=int(np.prod(shape))*np.dtype(dtype).itemsize; raw=f.read(size+1)
        if len(raw)!=size: raise ValueError('NIfTI payload size mismatch')
    return np.frombuffer(raw,dtype=dtype).reshape(shape,order='F'), a, h

def write_native(path, data, header):
    h=bytearray(header); dtype=np.dtype(data.dtype)
    if dtype==np.uint8: typ,bits=2,8
    elif dtype==np.uint16: typ,bits=512,16
    else: raise ValueError('Unsupported output label type')
    struct.pack_into('<hh',h,70,typ,bits);struct.pack_into('<fff',h,108,352,1,0)
    with open(path,'wb') as raw:
        with gzip.GzipFile(filename='',fileobj=raw,mode='wb',mtime=0) as f:
            f.write(h);f.write(data.astype(dtype.newbyteorder('<'),copy=False).tobytes(order='F'))

def bilateral(labels, affine):
    contact, old=lobe_geometry(labels,affine)
    bits=sum(r['bit'] for r in old['interfaces'] if r['cross_bilateral'])
    uncertain=(contact & bits)!=0; candidate=labels.copy();candidate[uncertain]=0
    _, new=lobe_geometry(candidate,affine)
    changes={k:{'removed_voxels':v['voxels']-new['lobes'][k]['voxels'],
                'removed_ml':v['volume_ml']-new['lobes'][k]['volume_ml'],
                'removed_fraction':(v['voxels']-new['lobes'][k]['voxels'])/max(1,v['voxels'])} for k,v in old['lobes'].items()}
    accepted=not new['cross_bilateral_contacts'] and all(v['removed_fraction']<=MAX_REMOVAL_FRACTION for v in changes.values()) and all(v['voxels']>0 for v in new['lobes'].values())
    def faces(q): return sum(sum(r['face_counts']) for r in q['interfaces'] if r['cross_bilateral'])
    return candidate,uncertain.astype(np.uint8),{'state':'CANDIDATE_REVIEW_PENDING' if accepted else 'BLOCKED',
        'original_contact_pairs':old['cross_bilateral_contacts'],'candidate_contact_pairs':new['cross_bilateral_contacts'],
        'original_contact_faces':faces(old),'candidate_contact_faces':faces(new),'removed_voxels':int(uncertain.sum()),
        'lobes':changes,'max_removed_fraction_per_lobe':MAX_REMOVAL_FRACTION,'method':'Quarantine both sides of each inter-lung shared face; no relabeling or filling'}

def surface(mask, affine):
    """Separate offline native-grid tetrahedral 0.5 iso-surface, no smoothing/repair."""
    box=bounds(mask)
    if not box: raise ValueError('Empty lobe')
    if any(lo==0 or hi==mask.shape[k] for k,(lo,hi) in enumerate(box)): raise ValueError('Acquisition boundary contact')
    m=np.pad(mask[tuple(slice(lo,hi) for lo,hi in box)],1)
    corners=np.array(list(itertools.product(range(2),repeat=3)),dtype=np.int32)
    c=[m[tuple(slice(v,v+n-1) for v,n in zip(corner,m.shape))] for corner in corners]
    lo=np.logical_and.reduce(c);hi=np.logical_or.reduce(c);p=np.argwhere(hi&~lo).astype(np.int32)
    vals=np.stack([w[tuple(p.T)] for w in c],axis=1);tris=[];count=0
    # Six conforming tetrahedra around the common 0–7 diagonal.
    for tet in ((0,1,3,7),(0,1,5,7),(0,2,3,7),(0,2,6,7),(0,4,5,7),(0,4,6,7)):
        xyz=corners[list(tet)];codes=vals[:,tet]@np.array([1,2,4,8]);
        for code in range(1,15):
            sel=p[codes==code]
            if not len(sel):continue
            inside=[j for j in range(4) if code&(1<<j)];outside=[j for j in range(4) if not code&(1<<j)]
            if len(inside)==2:
                i,j=inside;k,l=outside;v=[xyz[i]+xyz[k],xyz[i]+xyz[l],xyz[j]+xyz[l],xyz[j]+xyz[k]];patterns=((0,1,2),(0,2,3))
            else:
                v=[xyz[i]+xyz[j] for i in inside for j in outside];patterns=((0,1,2),)
            v=np.asarray(v);direction=xyz[outside].mean(axis=0)-xyz[inside].mean(axis=0)
            for pat in patterns:
                t=v[list(pat)]
                if np.dot(np.cross(t[1]-t[0],t[2]-t[0]),direction)<0:t=t[[0,2,1]]
                count+=len(sel)
                if count>FACE_BUDGET: raise ValueError('Offline mesh budget')
                tris.append(2*sel[:,None,:]+t)
    vertices,idx=np.unique(np.concatenate(tris).reshape(-1,3),axis=0,return_inverse=True)
    f=idx.reshape(-1,3).astype(np.int32);p=(vertices*.5+np.array([lo-1 for lo,_ in box]))@affine[:3,:3].T+affine[:3,3]
    if np.linalg.det(affine[:3,:3])<0:f=f[:,[0,2,1]]
    t=p[f]-p.mean(axis=0);vol=float(np.einsum('ij,ij->i',t[:,0],np.cross(t[:,1],t[:,2])).sum()/6)
    edge=np.concatenate([f[:,[0,1]],f[:,[1,2]],f[:,[2,0]]]);N=len(p)
    forward=edge[:,0]<edge[:,1];key=np.minimum(edge[:,0],edge[:,1]).astype(np.int64)*N+np.maximum(edge[:,0],edge[:,1]);order=np.argsort(key);keys=key[order]
    starts=np.r_[0,np.flatnonzero(keys[1:]!=keys[:-1])+1];counts=np.diff(np.r_[starts,len(keys)]);directions=np.add.reduceat(np.where(forward[order],1,-1),starts)
    boundary=int((counts==1).sum());nonmanifold=int((counts>2).sum());orientation=int(((counts==2)&(directions!=0)).sum());degenerate=int((np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1)==0).sum())
    mask_vol=int(mask.sum())*abs(np.linalg.det(affine[:3,:3]));error=(vol-mask_vol)/mask_vol
    accepted=not(boundary or nonmanifold or orientation or degenerate) and vol>0 and abs(error)<=.02
    return p,f,{'state':'CANDIDATE_REVIEW_PENDING' if accepted else 'BLOCKED','faces':len(f),'vertices':len(p),'boundary_edges':boundary,'nonmanifold_edges':nonmanifold,'inconsistent_orientation_edges':orientation,'degenerate_faces':degenerate,'mask_volume_ml':mask_vol/1000,'mesh_volume_ml':vol/1000,'relative_volume_error':error,'vertex_fans_assessed':False,'self_intersections_assessed':False,'print_certified':False,'method':'Conforming native-grid tetrahedra, 0.5 iso-surface; no smoothing'}

class Union:
    def __init__(self,n):self.parent=list(range(n));self.size=[1]*n
    def root(self,a):
        while self.parent[a]!=a:self.parent[a]=self.parent[self.parent[a]];a=self.parent[a]
        return a
    def join(self,a,b):
        a,b=self.root(a),self.root(b)
        if a==b:return False
        if self.size[a]<self.size[b]:a,b=b,a
        self.parent[b]=a;self.size[a]+=self.size[b];return True
    def summary(self):
        roots=np.array([self.root(i) for i in range(len(self.parent))]);_,n=np.unique(roots,return_counts=True)
        return roots,{'components':len(n),'largest_nodes':int(n.max()) if len(n) else 0,'largest_fraction':float(n.max()/len(roots)) if len(n) else 0.}

def bounded_path(mask,start,end,spacing,limit=BRIDGE_MM):
    # Dijkstra in an explicitly bounded local source-only window.
    import heapq
    start,end=tuple(start),tuple(end);q=[(0.,0.,start)];best={start:0.};parent={}
    if not mask[start] or not mask[end]:return None
    while q:
        _,d,u=heapq.heappop(q)
        if d!=best[u]:continue
        if u==end:
            path=[u]
            while path[-1]!=start:path.append(parent[path[-1]])
            return list(reversed(path)),d
        for i,step in enumerate(STEPS):
            v=tuple(u[k]+int(step[k]) for k in range(3));nd=d+spacing[i//2]
            if any(x<0 or x>=mask.shape[k] for k,x in enumerate(v)) or not mask[v] or nd>=best.get(v,float('inf')):continue
            # Six-neighbour physical Manhattan heuristic is admissible and exact in open space.
            priority=nd+sum(abs(v[k]-end[k])*spacing[k] for k in range(3))
            if priority>limit+1e-8:continue
            best[v]=nd;parent[v]=u;heapq.heappush(q,(priority,nd,v))
    return None

def connect(mask,g,affine):
    _,spacing=grid(mask.shape,affine);p=np.asarray(g['nodes_ijk'],dtype=int);xyz=p*spacing
    if p.ndim!=2 or p.shape[1]!=3 or not len(p) or np.any(p<0) or np.any(p>=np.array(mask.shape)) or not np.all(mask[tuple(p.T)]):raise ValueError('Invalid source nodes')
    u=Union(len(p));deg=np.zeros(len(p),dtype=int)
    for a,b in g['edges']:
        if not (0<=a<len(p) and 0<=b<len(p) and a!=b):raise ValueError('Invalid graph edge')
        u.join(a,b);deg[a]+=1;deg[b]+=1
    if not np.array_equal(deg,g['degrees']):raise ValueError('Source graph degree mismatch')
    roots,before=u.summary();box=bounds(mask);sl=tuple(slice(lo,hi) for lo,hi in box)
    components,n=ndi.label(mask[sl],structure=ndi.generate_binary_structure(3,1));local=p-np.array([lo for lo,_ in box]);membership=components[tuple(local.T)]
    counts=np.bincount(components.ravel())[1:]; pairs=cKDTree(xyz).query_pairs(BRIDGE_MM,output_type='ndarray')
    a,b=pairs.T;good=(roots[a]!=roots[b])&(membership[a]==membership[b]);pairs=pairs[good]
    # Bound trials: up to 3 closest candidates per original component pair.
    d=np.linalg.norm(xyz[pairs[:,0]]-xyz[pairs[:,1]],axis=1);order=np.argsort(d,kind='stable');trials={};links=[]
    for i in order:
        a,b=map(int,pairs[i]);key=tuple(sorted((int(roots[a]),int(roots[b]))))
        if u.root(a)==u.root(b) or trials.get(key,0)>=3:continue
        trials[key]=trials.get(key,0)+1
        found=bounded_path(mask,p[a],p[b],spacing)
        if found is None:continue
        path,length=found;u.join(a,b);deg[a]+=1;deg[b]+=1
        links.append({'endpoints':[a,b],'path_ijk':[list(map(int,x)) for x in path],'length_mm':float(length),'source_component':int(membership[a]),'kind':'SOURCE_MASK_PATH_NOT_VALIDATED_CENTERLINE'})
    # A longer path is justified only by explicit independent tile partitioning,
    # large source graph fragments on opposite sides, and the same native 6-component.
    # The offline path is an audit of mask continuity, NOT a repaired hydraulic edge.
    tile_ids=np.full(len(p),-1,dtype=int)
    for i,tile in enumerate(g.get('tiles',[])):
        b=np.asarray(tile['bounds_ijk']);inside=np.all((p>=b[:,0])&(p<b[:,1]),axis=1)
        if np.any((tile_ids>=0)&inside):raise ValueError('Overlapping source tiles')
        tile_ids[inside]=i
    fragments,fragment_sizes=np.unique(roots,return_counts=True)
    large=fragments[fragment_sizes>=100]
    for x,y in itertools.combinations(large,2):
        ix=np.flatnonzero(roots==x);iy=np.flatnonzero(roots==y)
        if u.root(int(ix[0]))==u.root(int(iy[0])):continue
        tx=np.unique(tile_ids[ix]);ty=np.unique(tile_ids[iy])
        if len(tx)!=1 or len(ty)!=1 or tx[0]<0 or ty[0]<0 or tx[0]==ty[0]:continue
        if len(np.unique(membership[ix]))!=1 or len(np.unique(membership[iy]))!=1 or membership[ix[0]]!=membership[iy[0]]:continue
        ds,nearest=cKDTree(xyz[ix]).query(xyz[iy],k=1)
        for k in np.argsort(ds,kind='stable')[:5]:
            if ds[k]>SEAM_PATH_MM:break
            a,b=int(ix[nearest[k]]),int(iy[k]);found=bounded_path(mask,p[a],p[b],spacing,SEAM_PATH_MM)
            if found is None:continue
            path,length=found;u.join(a,b);deg[a]+=1;deg[b]+=1
            links.append({'endpoints':[a,b],'path_ijk':[list(map(int,t)) for t in path],'length_mm':float(length),'source_component':int(membership[a]),'tiles':[int(tx[0]),int(ty[0])],'kind':'CROSS_TILE_SOURCE_CONTINUITY_NOT_VALIDATED_CENTERLINE'})
            break
    after_roots,after=u.summary()
    return links,after_roots,deg,{'state':'CANDIDATE_REVIEW_PENDING','before':before,'after':after,'native_6_components':int(n),'native_6_largest_voxel_fraction':float(counts.max()/counts.sum()),'native_components_without_graph':int(n-len(np.unique(membership))), 'added_paths':len(links),'added_path_length_mm':sum(x['length_mm'] for x in links),'max_local_path_mm':BRIDGE_MM,'max_cross_tile_path_mm':SEAM_PATH_MM,'cross_tile_paths':sum('tiles' in x for x in links),'original_cycle_rank':int(g['cycle_rank']),'candidate_cycle_rank':int(g['cycle_rank']),'unresolved_components':after['components'],'method':'Original graph plus bounded six-neighbour paths entirely inside same native source mask; no artery-vein links'}

def region_candidate(labels,affine,g,roots,deg,baseline,baseline_meta):
    values,n=np.unique(roots,return_counts=True);major=values[np.argmax(n)]
    # Do not reinterpret a disconnected fragment as a terminal in the dominant graph.
    elig=(roots==major)&(deg==1)&(np.asarray(g['degrees'])==1)&~np.asarray(g['seam_nodes'],bool)
    candidate_graph={**g,'degrees':np.where(elig,1,0),'seam_nodes':g['seam_nodes']}
    out,meta=territories(labels,affine,candidate_graph)
    original_map=np.zeros(len(baseline_meta['seeds'])+1,dtype=np.int32)-1
    for s in baseline_meta['seeds']:original_map[s['id']]=s['airway_node_id']
    new_map=np.zeros(len(meta['seeds'])+1,dtype=np.int32)-1
    for s in meta['seeds']:new_map[s['id']]=s['airway_node_id']
    # Count changed estimates separately; original map remains immutable.
    old_count=int(np.count_nonzero(baseline));new_count=int(np.count_nonzero(out));both=(baseline>0)&(out>0)
    changed=int(np.count_nonzero(original_map[baseline[both]]!=new_map[out[both]]));total=int(np.count_nonzero(labels))
    seed_labels=np.zeros(len(meta['seeds'])+1,dtype=np.uint8)
    for seed in meta['seeds']:seed_labels[seed['id']]=next(k for k,v in LOBES.items() if v==seed['lobe'])
    if np.any((out>0)&(seed_labels[out]!=labels)):raise ValueError('Cross-lobar assignment')
    if np.any((out>0)&(labels==0)) or new_count!=meta['assigned_voxels']:raise ValueError('Territory conservation')
    return out,meta,{'state':'CANDIDATE_REVIEW_PENDING' if new_count>old_count else 'NO_COVERAGE_GAIN','baseline_assigned':old_count,'candidate_assigned':new_count,'candidate_unassigned':total-new_count,'baseline_seed_count':len(baseline_meta['seeds']),'candidate_seed_count':len(meta['seeds']),'newly_assigned':int(np.count_nonzero((baseline==0)&(out>0))),'lost_assignments':int(np.count_nonzero((baseline>0)&(out==0))),'changed_overlapping_assignments':changed,'candidate_label_voxels':total,'max_distance_mm':meta['max_distance_mm'],'ambiguity_margin_mm':meta['ambiguity_margin_mm'],'method':'Dominant connected airway graph, unchanged Euclidean within-lobe thresholds. Geometric estimate only.'}

def dump(path,obj):path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def run(source,ct,receipt_hash,output):
    receipt=verify(source,ct,receipt_hash)
    shape,a,_=native(ct,header_only=True)
    def get(name):
        d,b,h=native(source/name)
        if d.shape!=shape or not np.allclose(a,b,rtol=0,atol=1e-5):raise ValueError('Native frame mismatch: '+name)
        return d,h
    labels,h=get(PATHS[0]);baseline,th=get(PATHS[4]); original_graph=read_json(source/PATHS[5]);original_territory=read_json(source/PATHS[6]);old_surface=read_json(source/PATHS[8]);old_quality=read_json(source/PATHS[7]);
    for obj in (original_graph,original_territory,old_surface,old_quality):
        if obj['ct_sha256']!=receipt['request']['normalized_sha256']:raise ValueError('CT binding mismatch')
    if original_graph['source_shape']!=list(shape) or not np.allclose(original_graph['voxel_to_ras_mm'],a,rtol=0,atol=1e-5):raise ValueError('Graph frame mismatch')
    if int(np.count_nonzero(baseline))!=original_territory['territories']['assigned_voxels']:raise ValueError('Territory count mismatch')
    output.mkdir(mode=0o700,parents=False,exist_ok=False)
    lab,uncertain,r1=bilateral(labels,a)
    report={'schema':'pulmo.dt08-refinement/1','source_receipt_sha256':receipt_hash,'source_ct_sha256':receipt['request']['normalized_sha256'],'source_artifacts':{p:receipt['assets'][p] for p in PATHS},'native_shape':list(shape),'voxel_to_ras_mm':a.tolist(),'clinical_navigation_allowed':False,'physiology_promotion_allowed':False,'R1':r1}
    print('R1',r1,flush=True)
    if r1['state']=='BLOCKED':dump(output/'report.json',report);return report
    write_native(output/'candidate-lobes.nii.gz',lab,h);write_native(output/'bilateral-uncertainty.nii.gz',uncertain,h)
    r2={};surfaces=[]
    for label,name in [(2,'LLL'),(5,'RLL')]:
        try:
            p,f,q=surface(lab==label,a);q['previous_reason']=old_surface['layers'][name].get('reason');r2[name]=q
            if q['state']=='CANDIDATE_REVIEW_PENDING':
                np.savez_compressed(output/(name+'.npz'),vertices_ras_mm=p,triangles=f);surfaces.append((name,p,f))
        except (ValueError,MemoryError) as e:r2[name]={'state':'BLOCKED','reason':str(e)}
        print('R2',name,r2[name],flush=True)
    if surfaces:
        try:(output/'lower-lobes-review.glb').write_bytes(glb(surfaces,frame(shape,a)))
        except ValueError as e:r2['display_export']={'state':'BLOCKED','reason':str(e)}
    report['R2']=r2; report['R3']={};network_candidates={}
    for name,path in zip(('airway','artery','vein'),PATHS[1:4]):
        m,_=get(path)
        if not np.all((m==0)|(m==1)):raise ValueError('Nonbinary network')
        g=original_graph['networks'][name]
        if int(m.sum())!=g['foreground_voxels']:raise ValueError('Source count mismatch')
        links,roots,deg,q=connect(m.astype(bool),g,a);report['R3'][name]=q;network_candidates[name]={'added_paths':links,'source_graph_sha256':receipt['assets'][PATHS[5]]['sha256']}
        if name=='airway':airway=(g,roots,deg)
        print('R3',name,q,flush=True)
    dump(output/'candidate-network-paths.json',network_candidates)
    out,meta,r4=region_candidate(lab,a,*airway,baseline,original_territory['territories']);write_native(output/'candidate-territories.nii.gz',out,th);dump(output/'candidate-territories.json',meta);report['R4']=r4;print('R4',r4,flush=True)
    # Round-trip all derived raster artifacts and verify original immutable bytes.
    for name,expected in [('candidate-lobes.nii.gz',lab),('bilateral-uncertainty.nii.gz',uncertain),('candidate-territories.nii.gz',out)]:
        d,b,_=native(output/name)
        if not np.array_equal(d,expected) or not np.array_equal(a,b):raise ValueError('Candidate serialization mismatch')
    verify(source,ct,receipt_hash)
    report['R5']={'state':'ENGINEERING_CHECKS_COMPLETE_REVIEW_PENDING','source_hashes_reverified':True,'raster_round_trip':True,'unchanged_production_gates':True,'anatomical_review_pending':True,'clinical_validation_pending':True,'coupled_physiology_allowed':False}
    report['candidate_artifacts']={p.name:{'sha256':sha(p),'bytes':p.stat().st_size} for p in output.iterdir() if p.is_file()}
    dump(output/'report.json',report);return report

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--source',type=Path,required=True);ap.add_argument('--ct',type=Path,required=True);ap.add_argument('--receipt-sha256',required=True);ap.add_argument('--output',type=Path,required=True);args=ap.parse_args();os.umask(0o077);run(args.source,args.ct,args.receipt_sha256,args.output)
if __name__=='__main__':main()
