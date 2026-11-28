import test from 'node:test';
import assert from 'node:assert/strict';
import '../anatomy/fissure-evidence.js';
const F=globalThis.PulmoFissureEvidence;
function fixture(kind='sheet'){
 const dims=[32,32,32],affine=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
 const labels=new Uint8Array(32**3),at=(x,y,z)=>x+32*(y+32*z);
 for(let z=3;z<29;z++)for(let y=3;y<29;y++)for(let x=3;x<29;x++)if(!(kind==='sheet'&&z===16))labels[at(x,y,z)]=1;
 const voxel=(x,y,z)=>kind==='sheet'?-800+700*Math.exp(-.5*((z-16)/.8)**2):kind==='tube'?-800+700*Math.exp(-.5*((x-16)**2+(y-16)**2)/.8**2):-800;
 return {volume:{dims,affine,voxel},labels,at};
}
test('symmetric Hessian identifies a rotated sheet normal and suppresses tubular curvature',()=>{
 const e=F.eigen(-50,-50,0,-50,0,0);
 assert.ok(Math.abs(e.values[0]+100)<1e-8);assert.ok(Math.abs(e.values[1])<1e-8);
 assert.ok(Math.abs(Math.abs(e.normal[0]+e.normal[1])-Math.sqrt(2))<1e-8);
 const s=fixture(),t=fixture('tube');
 const a=F.evaluate(s.volume,s.volume.dims,[1,1,1],s.labels);
 const b=F.evaluate(t.volume,t.volume.dims,[1,1,1],t.labels);
 assert.equal(a.report.status,'EVIDENCE_COMPUTED');
 assert.ok(a.score[s.at(16,16,16)]>=a.report.threshold);
 assert.ok(b.score[t.at(16,16,16)]<b.report.threshold);
 assert.ok(a.report.strong_sheet_cells>0);
 assert.ok(a.report.sides.every(s=>['UNRESOLVED','UNNAMED_REGION_PROPOSAL'].includes(s.status)));
});
test('uniform support does not produce artificial lobe partitions',()=>{
 const {volume,labels}=fixture('flat'),before=labels.slice(),r=F.evaluate(volume,volume.dims,[1,1,1],labels);
 assert.equal(r.report.strong_sheet_cells,0);
 assert.equal(r.report.sides[0].status,'UNRESOLVED');
 assert.equal(r.report.sides[0].assigned_cells,0);
 assert.ok(r.regions.every((v,i)=>v===(labels[i]===1?10:0)));
 assert.deepEqual(labels,before);
});
test('unresolved laterality or sheared source explicitly disables fissure inference',()=>{
 const {volume,labels}=fixture();
 const r=F.evaluate(volume,volume.dims,[1,1,1],Uint8Array.from(labels,v=>v?3:0));
 assert.equal(r.report.status,'NOT_ASSESSED');
 assert.ok(!r.score.some(Boolean));
 const a=volume.affine.map(row=>row.slice());a[0][1]=.5;
 const q=F.evaluate({...volume,affine:a},volume.dims,[1,1,1],labels);
 assert.equal(q.report.status,'NOT_ASSESSED');
});
