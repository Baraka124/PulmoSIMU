import test from 'node:test';
import assert from 'node:assert/strict';
import '../anatomy/integrated-case.js';
const C=globalThis.PulmoIntegratedCase,sha='a'.repeat(64);
const names=['source.nii','mask.raw','mask.json','airspace-labels.raw','airspace-labels.json','fissure-score.raw','fissure-regions.raw','fissure-evidence.json','airway-candidate.raw','airway-candidate.json','vascular-score.raw','vascular-labels.raw','vascular-scale.raw','vascular-evidence.json','quantitative-fields.f32','quantitative-ct.json','airspace-candidate.glb','reconstruction.json'];
function fixture(){
 const a=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],volume={dims:[8,8,8],affine:a};
 const report={case_id:'ct-'+sha,source_sha256:sha,assets:Object.fromEntries(names.map((n,i)=>[n,{sha256:i===0?sha:i.toString(16).padStart(64,'0'),bytes:i+1}])),quality:{
 analysis_grid:[4,4,4],component_metrics:[{name:'left_airspace_candidate',label:1,triangles:4}],
 quantitative_ct:{stride_vox:[2,2,2],status:'CANDIDATE_MEASURED',global:{mean_HU:-800},regions:[{label:1,mean_HU:-800}]},
 fissure_evidence:{status:'EVIDENCE_COMPUTED',sides:[]},airway_candidate:{status:'UNRESOLVED'},vascular_candidate:{status:'UNRESOLVED',components:[]}}};
 return {report,volume,a};
}
test('integrated registry preserves source identities and explicitly gates unresolved structures',()=>{
 const {report,volume,a}=fixture(),r=C.build(report,volume,a);
 assert.equal(r.provenance.length,18);
 assert.equal(r.objects.find(x=>x.id==='left_airspace_candidate').quantitative.mean_HU,-800);
 assert.equal(r.objects.find(x=>x.id==='proximal_airway_candidate').mesh,null);
 assert.ok(r.objects.every(x=>x.solver_ready===false&&x.clinical_navigation_allowed===false));
 assert.deepEqual(C.validate(r,report,volume,a),r);
 report.assets['integrated-case.json']={sha256:sha,bytes:10};assert.deepEqual(C.validate(r,report,volume,a),r);
 r.objects[1].mesh='invented';assert.throws(()=>C.validate(r,report,volume,a),/registry/);
});
test('archive writes exact regular TAR members, checksums and padding',async()=>{
 const b=new Uint8Array(await C.tar([['source.nii',new Blob(['abc'])],['case-report.json','{}']]).arrayBuffer());
 assert.equal(b.length,3072);
 const h=b.slice(0,512),decode=a=>new TextDecoder().decode(a);
 const sum=parseInt(decode(h.slice(148,156)),8);h.fill(32,148,156);
 assert.equal(sum,h.reduce((a,b)=>a+b,0));
 assert.equal(decode(b.slice(512,515)),'abc');assert.equal(decode(b.slice(1536,1538)),'{}');
 assert.ok(b.slice(2048).every(x=>x===0));
 assert.throws(()=>C.tar([['../bad','x']]),/Invalid archive/);
 assert.throws(()=>C.tar([['same','x'],['same','y']]),/Invalid archive/);
});
