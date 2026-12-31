const fs=require('node:fs'),assert=require('node:assert/strict');
require('./segmentation-review.js');
require('./segmentation-revisions.js');
require('./segmentation-graph.js');
require('./dt08-native-view.js');
const window={addEventListener(){}},motion=null,motionEpoch=0,twinFixtureVolume=null;
const location={search:'?referenceEmbed=1'}; // Existing pointer fixture is memory-only.
const src=fs.readFileSync(__dirname+'/inspector-app.js','utf8');
const controls=new Map(),$=id=>{
 if(!controls.has(id))controls.set(id,{valueAsNumber:({'draft-radius':2,'draft-min':-1024,'draft-max':-500})[id],
 before(){},style:{},getContext(){return {clearRect(){},fillText(){},fillRect(){}}},dataset:{},replaceChildren(){},append(){},querySelectorAll(){return []},addEventListener(k,f){this[k]=f},setPointerCapture(){},getBoundingClientRect:()=>({width:100,height:100,left:0,top:0})});
 return controls.get(id);
};
const document={createElement:()=>$('panel')},MutationObserver=class{observe(){}},requestAnimationFrame=()=>1;
const state={cross:[50,50,25],volume:{dims:[100,100,50],spacing:[1,1,2],voxel:x=>x<50?-800:100}},hash='a'.repeat(64),aff=[[1,0,0,0],[0,1,0,0],[0,0,2,0],[0,0,0,1]],dims=state.volume.dims;
const seg=PulmoSegmentation.bind({schema:'pulmosimu.study/1',source:{sha256:hash,dimensions:dims},spatial:{voxel_to_ras_mm:aff}},{schema:'pulmosimu.mask/1',ct_sha256:hash,mask_sha256:hash,dimensions:dims,structure:'lung',encoding:'uint8-x-fast-binary',voxel_to_ras_mm:aff},new Uint8Array(500000),hash);
const segLabels=PulmoSegmentation.labelBook();segLabels.register(seg);
function renderSlices(){}function updateSegUI(){}
eval(src.slice(src.indexOf('function imageBuffer'),src.indexOf('function renderSlice(plane)'))+src.slice(src.indexOf('function installDraftTools'),src.indexOf('let sliceScrollFrame')));
function stroke(mode,plane='axial',x=50,end=x){
 $('draft-mode').value=mode;
 const cv=$('mpr-'+plane),e={pointerId:1,button:0,isPrimary:true,clientX:x,clientY:50,preventDefault(){}};
 cv.pointerdown(e);e.clientX=end;cv.pointermove(e);cv.pointerup(e);
}
const click=id=>$('draft-'+id).onclick(),edits=()=>seg.patch().edits;
stroke('paint');assert.equal(edits().length,0);click('apply');assert.equal(edits().length,13);
click('undo');assert.equal(edits().length,0);click('redo');assert.equal(edits().length,13);
stroke('erase');click('cancel');assert.equal(edits().length,13);
stroke('erase');click('apply');assert.equal(edits().length,0);
for(const plane of ['coronal','sagittal']){stroke('paint',plane);click('apply');assert.equal(edits().length,7);click('undo');}
stroke('range','axial',40,60);click('apply');assert(edits().length>0&&edits().every(x=>x.index%100<50));
console.log('PASS: mask draft pointer operations on anisotropic fixture');
// Confirm a threshold-connected component cannot cross a high-HU barrier or bounded ROI.
const volume={dims:[9,7,5],spacing:[1,1,2],voxel:(x,y,z)=>x===4?100:-800};
const options={lo:-1000,hi:-500,radius:5};
const p=PulmoSegmentation.connected(volume,[2,3,2],options);
assert(p.length>0&&p.every(q=>q[0]<4&&Math.hypot(q[0]-2,q[1]-3,(q[2]-2)*2)<=5));
const blocked=PulmoSegmentation.connected(volume,[2,3,2],{...options,exclude:[{p:[3,3,2],radius:.9}]});
assert(blocked.length<p.length&&!blocked.some(q=>Math.hypot(q[0]-3,q[1]-3,(q[2]-2)*2)<=.9));
assert.throws(()=>PulmoSegmentation.connected(volume,[4,3,2],options));
assert.throws(()=>PulmoSegmentation.connected(volume,[2,3,2],{...options,limit:2}));
for(const [a,b] of [[0,1],[0,2],[1,2]]){
 const q=PulmoSegmentation.polygon([9,9,9],[[1,1],[3,1],[3,3],[1,3]],[a,b],5);
 assert.equal(q.length,9);assert(q.every(v=>v[3-a-b]===5));
}
const saved=seg.patch();seg.clear();
const changes=seg.planPatch(saved);assert(changes.length>0);seg.transact(changes);assert.deepEqual(seg.patch(),saved);
seg.transact(changes,true);assert.equal(seg.patch().edits.length,0);
assert.throws(()=>seg.planPatch({...saved,ct_sha256:'b'.repeat(64)}));
assert.throws(()=>seg.planPatch({...saved,edits:[saved.edits[0],saved.edits[0]]}));
assert.throws(()=>seg.transact([[ [0,0,0],1,0 ]]));
console.log('PASS: bounded HU growth, exclusion, all polygon planes, atomic patch reimport/undo, mismatch rejection');

const api=PulmoSegmentation;
const box=[[1,1],[4,1],[4,4],[1,4]];
for(const axes of [[0,1],[0,2],[1,2]]){
 const pts=api.interpolate([9,9,9],[.7,1.3,2],axes,{fixed:1,vertices:box},{fixed:4,vertices:box});
 assert.equal(pts.length,64);assert.equal(new Set(pts.map(p=>p.join(','))).size,64);
 assert.throws(()=>api.interpolate([9,9,9],[1,1,1],axes,{fixed:1,vertices:box},{fixed:1,vertices:box}));
}
const study={schema:'pulmosimu.study/1',source:{sha256:hash,dimensions:[4,4,4]},spatial:{voxel_to_ras_mm:aff}};
const raw=new Uint8Array(64);raw[21]=1;
function make(structure,bytes=raw,digest=hash){return api.bind(study,{schema:'pulmosimu.mask/1',ct_sha256:hash,mask_sha256:digest,dimensions:[4,4,4],structure,encoding:'uint8-x-fast-binary',voxel_to_ras_mm:aff},bytes,digest)}
const s1=make('RUL'),s2=make('RLL'),book=api.labelBook();book.register(s1);book.register(s2);s1.set([2,1,1],1);assert.equal(s2.at([2,1,1]),0);assert.equal(raw[22],0);s1.setLocked(true);assert.throws(()=>s1.clear());assert.throws(()=>s1.set([1,1,1],0));assert.throws(()=>s1.transact([[[1,1,1],1,0]]));assert.equal(book.register(make('RUL')),s1);assert.throws(()=>book.register(make('RUL',raw,'b'.repeat(64))));
const [header,data]=api.niftiMask(s1,aff),view=new DataView(header.buffer);assert.equal(view.getInt32(0,true),348);assert.equal(view.getFloat32(108,true),352);assert.equal(view.getFloat32(320,true),2);assert.equal(view.getInt16(254,true),1);assert.equal(data[22],1);assert.equal(raw[22],0);
const mesh=api.voxelSurface(s1,aff);assert.equal(mesh.faces.length,10);assert.equal(mesh.vertices.length,12);assert(api.surfaceOBJ(s1,aff).includes('# CT '+hash));assert.throws(()=>api.voxelSurface(s1,aff,{maxFaces:2}));
const mirrored=[[-1,0,0,0],[0,1,0,0],[0,0,2,0],[0,0,0,1]];
for(const a of [aff,mirrored]){const m=api.voxelSurface(s1,a);let vol=0;for(const f of m.faces)for(let k=1;k+1<f.length;k++){const [x,y,z]=[f[0],f[k],f[k+1]].map(i=>m.vertices[i]);vol+=(x[0]*(y[1]*z[2]-y[2]*z[1])+x[1]*(y[2]*z[0]-y[0]*z[2])+x[2]*(y[0]*z[1]-y[1]*z[0]))/6;}assert(Math.abs(vol-4)<1e-10);}
console.log('PASS: contour interpolation across three planes, independent labels, lock, duplicate base protection, NIfTI header and mask, RAS voxel surface winding and budget');
$('draft-mode').value='polygon-interpolate';$('draft-mode').onchange();
function drawContour(){for(const [x,y] of [[45,45],[48,45],[48,48],[45,48]])$('mpr-axial').pointerdown({button:0,isPrimary:true,clientX:x,clientY:y,preventDefault(){}});click('close-polygon');}
state.cross[2]=20;drawContour();assert.equal(edits().length,0);assert($('draft-hint').textContent.includes('First contour'));
state.cross[2]=23;drawContour();assert.equal(edits().length,0);assert($('draft-hint').textContent.includes('proposed voxels'));click('apply');assert(edits().length>0);click('undo');assert.equal(edits().length,0);
console.log('PASS: pointer contour capture, slice change, interpolation preview, apply and undo');
