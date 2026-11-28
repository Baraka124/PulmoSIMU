import test from 'node:test';
import assert from 'node:assert/strict';
import '../anatomy/fissure-evidence.js';
import '../anatomy/vascular-candidate.js';
const V=globalThis.PulmoVascularCandidate;
function fixture(kind='tube',flip=false){
 const dims=[32,32,32],N=32**3,s=flip?-1:1;
 const affine=[[s,0,0,flip?31:0],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
 const at=(x,y,z)=>x+32*(y+32*z),support=new Uint8Array(N),airway=new Uint8Array(N);
 const voxel=(x,y,z)=>-850+850*Math.exp(-.5*(kind==='sheet'?(x-16)**2:kind==='blob'?(x-16)**2+(y-16)**2+(z-16)**2:(x-16)**2+(y-16)**2)/1.5**2);
 for(let z=3;z<29;z++)for(let y=3;y<29;y++)for(let x=3;x<29;x++)if(voxel(x,y,z)<-450)support[at(x,y,z)]=1;
 return {volume:{dims,affine,voxel,ras:(x,y,z)=>[s*x+(flip?31:0),y,z]},support,airway,at};
}
function run(f){return V.run(f.volume,f.volume.dims,[1,1,1],f.support,f.airway);}
test('Hessian response discriminates bright tube from sheet, blob and dark tube',()=>{
 assert.ok(V.response([-150,-140,0])>.7);
 for(const e of [[-150,0,0],[-150,-140,-140],[150,140,0]])assert.equal(V.response(e),0);
 const t=fixture(),s=fixture('sheet'),b=fixture('blob');
 const r=run(t);
 assert.equal(r.quality.status,'CANDIDATE');
 assert.ok(r.score[t.at(16,16,16)]>=r.quality.threshold);
 assert.ok(run(s).score[s.at(16,16,16)]<r.quality.threshold);
 assert.ok(run(b).score[b.at(16,16,16)]<r.quality.threshold);
 assert.equal(r.quality.arterial_venous_identity,'UNRESOLVED');
 assert.equal(r.parts[0].name,'left_vascular_candidate');
 assert.equal(r.quality.retained_cells,r.quality.components.reduce((n,c)=>n+c.cells,0));
 assert.ok(r.parts[0].indices.every(i=>i<r.parts[0].pos.length/3));
 assert.ok(r.quality.components.every(c=>c.centroid_RAS_mm.every(Number.isFinite)));
});
test('recovered airway blocks are excluded; missing bilateral support is not assessed',()=>{
 const f=fixture();for(let z=0;z<32;z++)for(let y=13;y<=19;y++)for(let x=13;x<=19;x++)f.airway[f.at(x,y,z)]=1;
 const r=run(f);
 assert.equal(r.score[f.at(16,16,16)],0);
 assert.ok(!r.labels.some((v,i)=>v&&f.airway[i]));
 f.support.fill(0);assert.equal(run(f).quality.status,'NOT_ASSESSED');
});
test('physical centroid follows reflected source affine without changing region size',()=>{
 const a=run(fixture()),b=run(fixture('tube',true));
 assert.equal(a.quality.retained_cells,b.quality.retained_cells);
 assert.ok(Math.abs(a.quality.components[0].centroid_RAS_mm[0]+b.quality.components[0].centroid_RAS_mm[0]-31)<1e-10);
});
