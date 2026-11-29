import test from 'node:test';
import assert from 'node:assert/strict';
import '../anatomy/local-ct-case.js';
import '../anatomy/bilateral-airspace.js';
import '../anatomy/refined-airspace.js';
const C=globalThis.PulmoLocalCTCase,R=globalThis.PulmoRefinedAirspace;
function fixture({flip=false,bridge='none'}={}){
 const d=[48,40,24],sign=flip?-1:1,affine=[[2*sign,0,0,100-47*sign],[0,2,0,0],[0,0,2,0],[0,0,0,1]];
 return {dims:d,spatialUnit:2,affine,ras:(x,y,z)=>[100+sign*(2*x-47),2*y,2*z],
 voxel:(x,y,z)=>{
  if(x<2||x>=46||y<2||y>=38)return -1000;
  const yz=y>=5&&y<35&&z>=2&&z<22;
  const lateral=(x>=5&&x<20)||(x>=28&&x<43);
  const connection=x>=20&&x<28&&(bridge==='wide'||(bridge==='narrow'&&y===20&&z===12));
  return yz&&(lateral||connection)?-800:20;
 }};
}
function run(v){return R.refine(v,C.candidate(v),()=>{},true);}
function conservation(q){
 const counts=new Map();
 for(let i=0;i<q.mask.length;i++){
  assert.equal(Boolean(q.labelMap[i]),Boolean(q.mask[i]));
  counts.set(q.labelMap[i],(counts.get(q.labelMap[i])||0)+1);
 }
 assert.equal(q.quality.component_metrics.reduce((s,m)=>s+m.source_voxels,0),q.quality.source_voxels);
 for(const m of q.quality.component_metrics)assert.equal(counts.get(m.label),m.source_voxels);
}
test('bilateral candidates follow physical RAS direction even with reversed index orientation and nonzero origin',()=>{
 for(const flip of [false,true]){
  const q=run(fixture({flip}));
  assert.equal(q.quality.bilateral_partition.status,'BILATERAL_CANDIDATES');
  const [l,r]=q.quality.component_metrics;
  assert.equal(l.name,'left_airspace_candidate');assert.equal(r.name,'right_airspace_candidate');
  assert.ok(l.centroid_RAS_mm[0]<100&&r.centroid_RAS_mm[0]>100);
  assert.equal(q.labelMap[10+48*(20+40*12)],flip?2:1);
  assert.equal(q.labelMap[34+48*(20+40*12)],flip?1:2);
  conservation(q);
 }
});
test('narrow connection is retained as unresolved medial airspace, not removed or assigned to either side',()=>{
 const q=run(fixture({bridge:'narrow'}));
 assert.equal(q.quality.bilateral_partition.status,'BILATERAL_CANDIDATES');
 assert.equal(q.quality.bilateral_partition.method,'medial bottleneck with dominant lateral components');
 assert.equal(q.labelMap[23+48*(20+40*12)],3);
 assert.equal(q.mask[23+48*(20+40*12)],1);
 conservation(q);
});
test('broad connected support declines a forced bilateral split',()=>{
 const q=run(fixture({bridge:'wide'}));
 assert.equal(q.quality.bilateral_partition.status,'UNRESOLVED');
 assert.ok(q.quality.component_metrics.every(m=>m.name.startsWith('unresolved_')));
 conservation(q);
});

test('mixed-resolution second-case fixture conserves all native candidate voxels',()=>{
 const d=[64,64,24],affine=[[1,0,0,0],[0,1,0,0],[0,0,2,0],[0,0,0,1]];
 const v={dims:d,spatialUnit:2,affine,ras:(x,y,z)=>[x,y,2*z],voxel:(x,y,z)=>{
 x=Math.round(x);y=Math.round(y);z=Math.round(z);
 const outside=x<2||x>61||y<2||y>61,tube=(x-32)**2+(y-32)**2<=36;
 const lateral=z>=1&&z<23&&y>=8&&y<56&&((x>=5&&x<23)||(x>=41&&x<59));
 return outside?-1000:tube?-950:lateral?-800:20;
 }};
 conservation(run(v));
});
