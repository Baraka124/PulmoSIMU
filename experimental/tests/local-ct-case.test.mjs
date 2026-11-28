import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import '../anatomy/local-ct-case.js';
const C=globalThis.PulmoLocalCTCase;
function fixture(){
 const dims=[32,32,20],affine=[[2,0,0,-31],[0,2,0,-31],[0,0,2,-19],[0,0,0,1]];
 return {dims,affine,spatialUnit:2,ras:(i,j,k)=>[2*i-31,2*j-31,2*k-19],
   voxel:(i,j,k)=>{
    if(i<2||i>29||j<2||j>29)return -1000;
    if(i>=5&&i<17&&j>=5&&j<25&&k>=2&&k<18)return -800;
    if(i>=19&&i<27&&j>=5&&j<25&&k>=2&&k<18)return -850;
    return 20;
   }};
}
test('local CT candidate rejects exterior air and retains the largest internal component',()=>{
 const v=fixture(),q=C.candidate(v);
 assert.equal(q.mask.length,32*32*20);
 assert.equal(q.mask[0],0);
 assert.equal(q.mask[7+32*(8+32*5)],1);
 assert.equal(q.mask[22+32*(8+32*5)],1);
 assert.equal(q.quality.source_voxels,(12+8)*20*16);
 assert.equal(q.quality.selected_components,2);
 assert.equal(q.quality.candidate_volume_ml,51.2);
 assert.equal(q.quality.touches_source_boundary,false);
 assert.equal(q.quality.review,'PENDING');
});
test('generated GLB has exact binary framing and bounded physical positions',()=>{
 const q=C.candidate(fixture()),b=C.glb(q.pos,q.indices),v=new DataView(b);
 assert.equal(v.getUint32(0,true),0x46546c67);
 assert.equal(v.getUint32(4,true),2);
 assert.equal(v.getUint32(8,true),b.byteLength);
 const n=v.getUint32(12,true),doc=JSON.parse(new TextDecoder().decode(new Uint8Array(b,20,n)));
 assert.equal(doc.nodes[0].name,'lung_airspace_candidate');
 assert.equal(doc.accessors[1].count/3,q.quality.triangles);
 assert.equal(v.getUint32(20+n,true),q.pos.byteLength+q.indices.byteLength);
 assert.ok(doc.accessors[0].min.every(x=>Math.abs(x)<.1));
 assert.ok(doc.accessors[0].max.every(x=>Math.abs(x)<.1));
});
test('reject wrong physical units and absence of interior candidate',()=>{
 assert.throws(()=>C.candidate({...fixture(),spatialUnit:1}),/millimetre/);
 assert.throws(()=>C.candidate({...fixture(),voxel:(i)=>i<2?-1000:20}),/No sufficiently large/);
});
test('single source input starts the worker and automatically binds the generated artifacts',()=>{
 const page=readFileSync(new URL('../anatomy-inspector.html',import.meta.url),'utf8');
 const app=readFileSync(new URL('../anatomy/inspector-app.js',import.meta.url),'utf8');
 assert.match(page,/id="case-ct-file"/);
 assert.match(app,/new Worker\('\.\/anatomy\/local-ct-case-worker\.js/);
 assert.match(app,/await loadNifti\(file\)/);
 assert.match(app,/await loadModel\(new File\(\[data\.glb\]/);
 assert.match(app,/await loadManifest\(new File\(\[data\.manifest\]/);
 assert.match(app,/seg=window\.PulmoSegmentation\.bind\(currentStudy\(\),segManifest,segBytes,segDigest\)/);
 assert.match(app,/window\.PulmoLocalCaseStatus/);
});
