import test from 'node:test';
import assert from 'node:assert/strict';
import '../anatomy/local-quantitative-ct.js';
const Q=globalThis.PulmoLocalQuantitativeCT;
function fixture(){
 const dims=[5,2,1],affine=[[-2,0,0,8],[0,1,0,0],[0,0,3,0],[0,0,0,1]],hu=[-1000,-950,-900,-800,-1050,-700,-600,-500,-450,0];
 const labels=Uint8Array.from([1,1,1,2,2,1,2,0,3,0]),airway=Uint8Array.from([0,0,1,0,0,0,0,0,0,0]);
 return {volume:{dims,affine,voxel:(x,y,z)=>hu[x+5*y]},shape:[3,1,1],stride:[2,2,1],labels,airway};
}
test('exact native supported statistics and composition conservation',()=>{
 const f=fixture(),r=Q.run(f.volume,f.shape,f.stride,f.labels,f.airway),q=r.quality,g=q.global;
 const expected=[-1000,-950,-800,-1050,-700,-600,-450],mean=expected.reduce((a,b)=>a+b,0)/expected.length;
 assert.equal(q.source_candidate_voxels,8);assert.equal(q.excluded_airway_voxels,1);assert.equal(g.voxels,7);
 assert.ok(Math.abs(g.mean_HU-mean)<1e-10);
 assert.ok(Math.abs(g.std_HU-Math.sqrt(expected.reduce((s,x)=>s+(x-mean)**2,0)/7))<1e-10);
 assert.equal(g.below_minus950_fraction,2/7);assert.equal(g.below_minus856_fraction,3/7);
 assert.equal(g.model_valid_voxels,6);assert.equal(q.voxel_volume_ml,.006);
 assert.ok(Math.abs(g.air_equivalent_ml+g.tissue_equivalent_ml-g.model_valid_volume_ml)<1e-12);
 assert.equal(g.histogram_counts.reduce((a,b)=>a+b,0),7);
 assert.equal(q.regions.reduce((s,x)=>s+x.voxels,0),7);
 assert.equal(q.respiratory_phase,'UNKNOWN');
});
test('block fields respect partial blocks, support counts and invalid mixture values',()=>{
 const f=fixture(),r=Q.run(f.volume,f.shape,f.stride,f.labels,f.airway),v=r.fields;
 assert.equal(v.length,15);assert.equal(v[0],4);assert.equal(v[5],2);assert.equal(v[10],1);
 assert.equal(v[14],0);assert.equal(v[13],0);
 // Last cell contains -1050 HU only; zero fill is explicitly not a measurement.
 assert.equal(v[11],-1050);
 assert.equal(v[4]+v[9]+v[14],6);
});
test('empty support remains unassessed, invalid source data fails closed',()=>{
 const f=fixture();f.labels.fill(0);const r=Q.run(f.volume,f.shape,f.stride,f.labels,f.airway);
 assert.equal(r.quality.status,'NOT_ASSESSED');assert.equal(r.quality.global.mean_HU,null);assert.ok(!r.fields.some(Boolean));
 f.labels[0]=1;assert.throws(()=>Q.run({...f.volume,voxel:()=>NaN},f.shape,f.stride,f.labels,f.airway),/Nonfinite/);
});
