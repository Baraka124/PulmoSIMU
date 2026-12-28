"""Owner-scoped DT08.4 review publication. Never changes the anatomy package.
The display is a separate, bounded five-lobe candidate plus original network meshes.
"""
import argparse
import json
import os
import resource
import struct
from pathlib import Path
import numpy as np
import dt08_refinement as refinement
from atlas_mesh import frame, glb
from atlas_territories import LOBES

PROFILE='DT08.4-R1-R5-HOSTED/1'
DISPLAY_PROFILE='DT08.4-REVIEW-DISPLAY/1'
SOURCE_GL='atlas/surfaces/atlas.glb'
SOURCE_PATHS=refinement.PATHS+(SOURCE_GL,)
DISPLAY_NAME='candidate-atlas-review.glb'
MAX_TRIANGLES=1_800_000
MAX_LAYER=600_000
NETWORKS=('airway','artery','vein')


def receipt_meta(path):
    return {'bytes':path.stat().st_size,'sha256':refinement.sha(path)}


def source_networks(source, report, receipt):
    """Strictly read the three existing native network meshes, in the same RAS frame."""
    path=source/SOURCE_GL
    expected=receipt['assets'][SOURCE_GL]
    if path.is_symlink() or receipt_meta(path)!=expected or expected['bytes']>128*1024**2:
        raise ValueError('Native display receipt mismatch')
    q=refinement.read_json(source/'atlas/surfaces/quality.json')
    transform=frame(report['native_shape'],np.asarray(report['voxel_to_ras_mm']))
    if q['glb_units']!='m' or q['glb']!='atlas.glb' or not np.allclose(q['model_from_ras_mm'],transform,rtol=0,atol=1e-8):
        raise ValueError('Native display frame mismatch')
    data=path.read_bytes()
    if len(data)<28:raise ValueError('GLB truncated')
    magic,version,total,json_size,json_type=struct.unpack_from('<4sIIII',data)
    if magic!=b'glTF' or version!=2 or total!=len(data) or json_type!=0x4e4f534a or not 0<json_size<=1048576 or json_size%4 or 28+json_size>len(data):raise ValueError('GLB header')
    doc=json.loads(data[20:20+json_size]);size,kind=struct.unpack_from('<II',data,20+json_size);start=28+json_size
    if kind!=0x004e4942 or size!=len(data)-start or doc['buffers']!=[{'byteLength':size}] or doc.get('extensionsRequired'):raise ValueError('GLB buffer')
    if len(doc['nodes'])!=len(doc['meshes']) or len(doc['nodes'])>8 or doc['scenes'][doc['scene']]['nodes']!=list(range(len(doc['nodes']))):raise ValueError('GLB scene')
    def accessor(index,typ,component,components,budget):
        if type(index) is not int or index<0:raise ValueError('GLB accessor')
        a=doc['accessors'][index];bv=doc['bufferViews'][a['bufferView']]
        if a['type']!=typ or a['componentType']!=component or a.get('sparse') or a.get('normalized') or bv['buffer']!=0 or bv.get('byteStride') or type(a['count']) is not int or not 0<a['count']<=budget:raise ValueError('GLB accessor')
        off=bv.get('byteOffset',0);inner=a.get('byteOffset',0);length=a['count']*components*4
        if min(off,inner,bv['byteLength'])<0 or (off+inner)%4 or inner+length>bv['byteLength'] or off+bv['byteLength']>size:raise ValueError('GLB bounds')
        return np.frombuffer(data,dtype='<f4' if component==5126 else '<u4',offset=start+off+inner,count=a['count']*components).reshape(-1,components)
    results=[];seen=set();inv=np.linalg.inv(transform)
    for i,node in enumerate(doc['nodes']):
        name=node['name']
        if name in seen or name not in set(LOBES.values())|set(NETWORKS) or node['mesh']!=i or any(k in node for k in ('matrix','translation','rotation','scale','children')):raise ValueError('GLB layer identity')
        seen.add(name)
        if name not in NETWORKS:continue
        mesh=doc['meshes'][i]
        if mesh['name']!=name or len(mesh['primitives'])!=1:raise ValueError('GLB mesh identity')
        p=mesh['primitives'][0]
        if p.get('mode',4)!=4 or p.get('extensions') or p.get('targets'):raise ValueError('GLB primitive')
        xyz=accessor(p['attributes']['POSITION'],'VEC3',5126,3,1_000_000)
        idx=accessor(p['indices'],'SCALAR',5125,1,MAX_LAYER*3).reshape(-1,3)
        if not np.isfinite(xyz).all() or int(idx.max())>=len(xyz) or len(idx)!=q['layers'][name]['faces']:raise ValueError('GLB native source audit mismatch')
        results.append((name,xyz.astype(float)@inv[:3,:3].T+inv[:3,3],idx.astype(np.int32)))
    if {r[0] for r in results}!=set(NETWORKS):raise ValueError('Native network display incomplete')
    return results,expected


def coarse_labels(labels,affine,factors):
    """Strict majority of all native voxels in each block. No shared label ownership."""
    factors=np.asarray(factors,dtype=int);shape=np.asarray(labels.shape);pad=(-shape)%factors
    x=np.pad(labels,[(0,int(v)) for v in pad]);dims=(np.asarray(x.shape)//factors).tolist()
    x=x.reshape(dims[0],factors[0],dims[1],factors[1],dims[2],factors[2])
    y=np.zeros(dims,dtype=np.uint8)
    for label in LOBES:
        n=(x==label).sum(axis=(1,3,5));y[n>int(np.prod(factors))//2]=label
    t=np.eye(4);t[:3,:3]=np.diag(factors);t[:3,3]=(factors-1)/2
    return y,affine@t


def display(source, output, report, receipt):
    # Full-resolution R2 arrays are retained separately; interactive triangle caps
    # are not raised. The three original network surfaces are not coarsened.
    networks,source_meta=source_networks(source,report,receipt)
    labels,a,_=refinement.native(output/'candidate-lobes.nii.gz');transform=frame(labels.shape,a)
    native_voxel=abs(float(np.linalg.det(a[:3,:3])));volume={k:int(np.count_nonzero(labels==k))*native_voxel for k in LOBES}
    network_faces=sum(len(f) for _,_,f in networks)
    if network_faces>=MAX_TRIANGLES:raise ValueError('Native network triangle budget')
    layers=None;audit=None
    # Never make the native grid label or a fine vascular branch more coarse to
    # force a display. Only the five lobar DISPLAY surfaces can be decimated.
    for factors in ((2,2,1),(3,3,1),(4,4,1),(3,3,2),(4,4,2)):
        coarse,ca=coarse_labels(labels,a,factors);candidate=[];rows={};total=network_faces
        try:
            for k,name in LOBES.items():
                p,f,q=refinement.surface(coarse==k,ca)
                err=(q['mesh_volume_ml']*1000-volume[k])/volume[k]
                if q['state']!='CANDIDATE_REVIEW_PENDING' or abs(err)>.05 or len(f)>MAX_LAYER or total+len(f)>MAX_TRIANGLES:raise ValueError('Display guard')
                candidate.append((name,p,f));total+=len(f)
                rows[name]={'representation':'COARSE_MAJORITY_DISPLAY_ONLY','faces':len(f),'native_candidate_voxels':int(round(volume[k]/native_voxel)),'native_candidate_volume_ml':volume[k]/1000,'display_mesh_volume_ml':q['mesh_volume_ml'],'relative_volume_error':err}
        except (ValueError,MemoryError,ZeroDivisionError):continue
        layers=networks+candidate;audit=rows;break
    if layers is None:raise ValueError('Complete display not available within guard')
    for name,p,f in networks:audit[name]={'representation':'ORIGINAL_NATIVE_NETWORK_SURFACE','faces':len(f),'source_sha256':source_meta['sha256']}
    path=output/DISPLAY_NAME
    path.write_bytes(glb(layers,transform))
    return {'state':'DISPLAY_REVIEW_PENDING','profile':DISPLAY_PROFILE,'asset':DISPLAY_NAME,'layers':audit,'triangles':sum(v['faces'] for v in audit.values()),'native_network_source':source_meta,'lobar_block_factors':list(factors),'model_from_ras_mm':transform.tolist(),'ras_from_model':np.linalg.inv(transform).tolist(),'display_only':True,'clinical_navigation_allowed':False,'candidate_paths_rendered':False,'native_geometry_replaced':False}


def run(source,ct,receipt_sha,output):
    report=refinement.run(source,ct,receipt_sha,output)
    receipt=refinement.verify(source,ct,receipt_sha)
    meta=receipt['assets'][SOURCE_GL];native=source/SOURCE_GL
    if native.is_symlink() or receipt_meta(native)!=meta:raise ValueError('Original atlas GLB changed')
    report['source_artifacts'][SOURCE_GL]=meta
    report['profile']=PROFILE;report['review']='PENDING'
    if report['R1']['state']=='CANDIDATE_REVIEW_PENDING' and all(report.get('R2',{}).get(n,{}).get('state')=='CANDIDATE_REVIEW_PENDING' for n in ('LLL','RLL')):
        try:report['display']=display(source,output,report,receipt)
        except (ValueError,KeyError,IndexError,TypeError,MemoryError,RuntimeError,struct.error,OverflowError):
            (output/DISPLAY_NAME).unlink(missing_ok=True)
            report['display']={'state':'BLOCKED','reason':'DISPLAY_SOURCE_OR_RESOURCE_GUARD','display_only':True,'clinical_navigation_allowed':False}
    else:report['display']={'state':'BLOCKED','reason':'NATIVE_CANDIDATE_REVIEW_REQUIRED','display_only':True,'clinical_navigation_allowed':False}
    # Exclude report (its own SHA is bound by the publication, not itself).
    report['candidate_artifacts']={p.name:receipt_meta(p) for p in output.iterdir() if p.is_file() and p.name!='report.json'}
    refinement.dump(output/'report.json',report)
    refinement.dump(output/'experiment.json',{'profile':PROFILE})
    return report


def main():
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    resource.setrlimit(resource.RLIMIT_FSIZE,(256*1024**2,256*1024**2))
    resource.setrlimit(resource.RLIMIT_CPU,(480,490))
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('ct',type=Path);p.add_argument('receipt_sha');p.add_argument('output',type=Path);a=p.parse_args();run(a.source,a.ct,a.receipt_sha,a.output)
if __name__=='__main__':main()
