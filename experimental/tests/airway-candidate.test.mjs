import test from 'node:test';
import assert from 'node:assert/strict';
import '../anatomy/airway-candidate.js';
const A=globalThis.PulmoAirwayCandidate;
function fixture({flip=false,ambiguous=false,empty=false}={}){
 const dims=[64,64,20],sign=flip?-1:1,affine=[[1,0,0,-32],[0,1,0,-32],[0,0,2*sign,flip?38:0],[0,0,0,1]];
 const disk=(x,y,cx,cy,r)=>(x-cx)**2+(y-cy)**2<=r*r;
 return {dims,affine,ras:(x,y,z)=>[x-32,y-32,flip?38-2*z:2*z],voxel:(x,y,z)=>{
   const k=flip?19-z:z;
   if(x<2||y<2||x>61||y>61)return -1000;
   if(empty)return 20;
   if(ambiguous)return disk(x,y,26,32,3.5)||disk(x,y,36,32,3.5)?-950:20;
   if(k>=11)return disk(x,y,32,32,6)?-950:20;
   if(k>=6)return disk(x,y,28,32,3)||disk(x,y,36,32,3)?-950:20;
   return x>=7&&x<=56&&y>=7&&y<=56?-950:20;
 }};
}
test('persistent superior lumen branches, rejects expanding parenchymal leakage and conserves mask',()=>{
 const v=fixture(),r=A.run(v),q=r.quality;
 assert.equal(q.status,'CANDIDATE');
 assert.equal(q.seed_slice,17);
 assert.equal(q.last_tracked_slice,6);
 assert.equal(q.branching_events,1);
 assert.ok(q.rejected_components>0);
 assert.equal(r.mask.reduce((a,b)=>a+b,0),q.retained_voxels);
 assert.equal(r.edges.length,r.nodes.length-1);
 assert.ok(r.nodes.every(n=>n.centroid_RAS_mm.every(Number.isFinite)&&n.area_mm2>0));
 assert.ok(!r.mask.slice(0,64*64*6).some(Boolean));
 assert.equal(r.part.name,'proximal_airway_candidate');
 assert.equal(r.part.indices.length/3,q.surface_triangles);
 assert.ok(r.part.indices.every(i=>i<r.part.pos.length/3));
});
test('superior-to-inferior tracking is invariant to reversed source slice order',()=>{
 const a=A.run(fixture()),b=A.run(fixture({flip:true}));
 assert.equal(a.quality.retained_voxels,b.quality.retained_voxels);
 assert.equal(b.quality.seed_slice,2);
 assert.equal(b.quality.last_tracked_slice,13);
 assert.deepEqual(a.nodes.map(n=>n.centroid_RAS_mm),b.nodes.map(n=>n.centroid_RAS_mm));
});
test('ambiguous compact airspaces and absent seed remain unresolved without invented geometry',()=>{
 for(const v of [fixture({ambiguous:true}),fixture({empty:true})]){
  const r=A.run(v);
  assert.equal(r.quality.status,'UNRESOLVED');assert.equal(r.part,null);
  assert.ok(!r.mask.some(Boolean));assert.equal(r.nodes.length,0);
 }
});
