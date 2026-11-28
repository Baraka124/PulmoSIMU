import test from 'node:test';
import assert from 'node:assert/strict';
import '../anatomy/local-ct-case.js';
import '../anatomy/refined-airspace.js';
const C=globalThis.PulmoLocalCTCase,R=globalThis.PulmoRefinedAirspace;
function fixture({fine=false,flip=false}={}){
 const s=fine?1:2,d=fine?[64,64,40]:[32,32,20],scale=2/s,sign=flip?-1:1;
 const affine=[[s*sign,0,0,-sign*(d[0]-1)*s/2],[0,s,0,0],[0,0,s,0],[0,0,0,1]];
 return {dims:d,spatialUnit:2,affine,ras:(x,y,z)=>[sign*(x-(d[0]-1)/2)*s,y*s,z*s],
 voxel:(x,y,z)=>{
  if(x<2*scale||x>=30*scale||y<2*scale||y>=30*scale)return -1000;
  const interior=y>=5*scale&&y<25*scale&&z>=2*scale&&z<18*scale&&((x>=5*scale&&x<17*scale)||(x>=19*scale&&x<27*scale));
  if(fine&&x===12&&y===14&&z===8)return 40;
  return interior?-800:20;
 }};
}
function signedVolume(p){
 let v=0;for(let i=0;i<p.indices.length;i+=3){
 const a=p.indices[i]*3,b=p.indices[i+1]*3,c=p.indices[i+2]*3,x=p.pos;
 v+=(x[a]*(x[b+1]*x[c+2]-x[b+2]*x[c+1])+x[a+1]*(x[b+2]*x[c]-x[b]*x[c+2])+x[a+2]*(x[b]*x[c+1]-x[b+1]*x[c]))/6;
 }return v;
}
test('native refinement removes higher-HU voxels inside coarse support without adding outside it',()=>{
 const v=fixture({fine:true}),base=C.candidate(v),original=base.mask.slice(),q=R.refine(v,base);
 const id=12+64*(14+64*8);
 assert.equal(original[id],1);assert.equal(q.mask[id],0);
 assert.equal(q.quality.removed_coarse_voxels,1);
 assert.equal(q.quality.source_voxels,base.quality.source_voxels-1);
 assert.ok(q.mask.every((x,i)=>x<=original[i]));
 assert.equal(q.quality.component_metrics.reduce((sum,m)=>sum+m.source_voxels,0),q.quality.source_voxels);
});
test('independent components retain physical centroids and outward surface winding on either affine handedness',()=>{
 for(const flip of [false,true]){
  const v=fixture({flip}),q=R.refine(v,C.candidate(v));
  assert.equal(q.parts.length,2);assert.equal(q.quality.source_voxels,6400);
  assert.equal(q.quality.component_metrics[0].volume_ml,30.72);
  assert.ok(q.quality.component_metrics[0].centroid_RAS_mm[0]*(flip?-1:1)<0);
  assert.ok(q.quality.component_metrics[1].centroid_RAS_mm[0]*(flip?-1:1)>0);
  assert.ok(q.parts.every(p=>signedVolume(p)>0));
  const b=R.glb(q.parts),dv=new DataView(b),n=dv.getUint32(12,true);
  const gltf=JSON.parse(new TextDecoder().decode(new Uint8Array(b,20,n)));
  assert.equal(gltf.meshes.length,2);assert.equal(gltf.nodes.length,2);
  assert.deepEqual(gltf.nodes.map(n=>n.name),q.parts.map(p=>p.name));
  assert.equal(dv.getUint32(8,true),b.byteLength);
  assert.equal(q.quality.review,'PENDING');
 }
});
