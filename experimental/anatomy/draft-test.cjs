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
