const fs=require('node:fs'),assert=require('node:assert/strict');
require('./segmentation-review.js');
const src=fs.readFileSync(__dirname+'/inspector-app.js','utf8');
const controls=new Map(),$=id=>{
 if(!controls.has(id))controls.set(id,{valueAsNumber:({'draft-radius':2,'draft-min':-1024,'draft-max':-500})[id],
 before(){},querySelectorAll(){return []},addEventListener(k,f){this[k]=f},setPointerCapture(){},getBoundingClientRect:()=>({width:100,height:100,left:0,top:0})});
 return controls.get(id);
};
const document={createElement:()=>$('panel')},MutationObserver=class{observe(){}},requestAnimationFrame=()=>1;
const state={cross:[50,50,25],volume:{dims:[100,100,50],spacing:[1,1,2],voxel:x=>x<50?-800:100}},hash='a'.repeat(64),aff=[[1,0,0,0],[0,1,0,0],[0,0,2,0],[0,0,0,1]],dims=state.volume.dims;
const seg=PulmoSegmentation.bind({schema:'pulmosimu.study/1',source:{sha256:hash,dimensions:dims},spatial:{voxel_to_ras_mm:aff}},{schema:'pulmosimu.mask/1',ct_sha256:hash,mask_sha256:hash,dimensions:dims,structure:'lung',encoding:'uint8-x-fast-binary',voxel_to_ras_mm:aff},new Uint8Array(500000),hash);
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
