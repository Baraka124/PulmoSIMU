const {test,before}=require('node:test'),assert=require('node:assert/strict'),{gzipSync}=require('node:zlib');
let A,B;
before(async()=>{A=await import('../../experimental/anatomy/dt08-anatomy.mjs');B=await import('../../experimental/anatomy/dt08-profile-bridge.mjs')});
const shape=[12,10,8],size=shape.reduce((a,b)=>a*b);
function nifti(mask){
 const b=new ArrayBuffer(352+size*(mask?1:2)),v=new DataView(b),data=new Uint8Array(b);
 v.setInt32(0,348,true);[3,...shape,1,1,1,1].forEach((n,j)=>v.setInt16(40+2*j,n,true));
 v.setInt16(70,mask?2:512,true);v.setInt16(72,mask?8:16,true);
 [1,2,3,4,1,1,1,1].forEach((n,j)=>v.setFloat32(76+4*j,n,true));
 v.setFloat32(108,352,true);v.setFloat32(112,1,true);v.setFloat32(116,mask?0:-1024,true);v.setUint8(123,2);
 v.setInt16(254,1,true);[2,0,0,-12,0,3,0,-15,0,0,4,-16].forEach((n,j)=>v.setFloat32(280+4*j,n,true));
 data.set([110,43,49,0],344);
 return b;
}
function fixture(){
 const ct=nifti(false),labels=nifti(true),d=new Uint8Array(labels,352);
 const put=(x,y,z,l)=>{d[x+12*(y+10*z)]=l};
 // Disjoint manufactured components: 2,3,4,5,6 voxels; no real anatomy.
 for(const [l,x,y,z,n] of [[1,2,2,2,2],[2,2,4,2,3],[3,8,2,2,4],[4,8,4,2,5],[5,8,6,2,6]])
  for(let j=0;j<n;j++)put(x+(j%2),y,z+Math.floor(j/2),l);
 return {ct,labels};
}
async function receipt(ct,labels){
 return {schema:'pulmo.dt08-input/1',ct_sha256:await A.digest(ct),lobes_sha256:labels?await A.digest(labels):null,
  acquisition_phase:'UNKNOWN',label_convention:'PULMO_ATLAS_1_LUL_2_LLL_3_RUL_4_RML_5_RLL',same_source_attested:true};
}
async function inspect(ct,labels){return A.inspectSource({ct,labels,manifest:await receipt(ct,labels)})}
const close=(a,b,tol=1e-10)=>assert.ok(Math.abs(a-b)<tol, a+' != '+b);
test('native count, determinant, centroid, bounds and fractions are analytic',async()=>{
 const {ct,labels}=fixture(),r=await inspect(ct,labels);
 assert.equal(r.state,'NATIVE_LOBES_REVIEW_PENDING');close(r.grid.voxel_volume_ml,.024);
 assert.deepEqual(r.lobar.lobes.map(r=>r.voxel_count),[2,3,4,5,6]);
 assert.deepEqual(r.lobar.lobes[0].centroid_ras_mm,[-7,-9,-8]);assert.deepEqual(r.lobar.lobes[0].bounds_ijk,[[2,4],[2,3],[2,3]]);
 close(r.lobar.total_labeled_volume_ml,.48);close(r.lobar.lobes.reduce((s,r)=>s+r.fraction,0),1);
 assert.equal(r.clinical_validated,false);assert.equal(r.anatomical_review,'PENDING');
});
test('source-only is informative but cannot invent lobes',async()=>{
 const {ct}=fixture(),r=await inspect(ct,null);
 assert.equal(r.state,'SOURCE_VERIFIED_MASK_MISSING');assert.equal(r.lobar,null);
 assert.throws(()=>B.volumeScenario(r,{}),/five-lobe/);
});
test('gzip supports existing native NIfTI mask format and binds compressed byte identity',async()=>{
 const {ct,labels}=fixture(),bin=gzipSync(new Uint8Array(labels)),gz=Uint8Array.from(bin).buffer;
 const a=await inspect(ct,labels),b=await inspect(ct,gz);
 assert.deepEqual(a.lobar,b.lobar);assert.notEqual(a.lobes_sha256,b.lobes_sha256);
});
test('reject stale hashes, unbound label source, wrong convention, unmatched grid, non-mm, noninteger scaling, bad values',async()=>{
 const {ct,labels}=fixture();const m=await receipt(ct,labels);
 for(const edit of [m=>m.ct_sha256='0'.repeat(64),m=>m.lobes_sha256='0'.repeat(64),m=>m.same_source_attested=false,m=>m.label_convention='UNKNOWN',m=>m.lobes_sha256=null])
  {const copy=structuredClone(m);edit(copy);await assert.rejects(A.inspectSource({ct,labels,manifest:copy}))}
 await assert.rejects(A.inspectSource({ct,manifest:m}),/missing/);
 for(const edit of [b=>new DataView(b).setFloat32(292,-11,true),b=>new DataView(b).setUint8(123,1),
  b=>new DataView(b).setFloat32(112,2,true),b=>new DataView(b).setUint8(352,6),
  b=>new DataView(b).setInt16(252,1,true),b=>new DataView(b).setUint8(344,0)]){
  const copy=labels.slice(0);edit(copy);await assert.rejects(inspect(ct,copy));
 }
});
test('missing lobe, grid-edge, cross-bilateral contact and reversed laterality block scenario',async()=>{
 const {ct,labels}=fixture();
 for(const [edit,flag] of [
  [d=>{for(let j=0;j<d.length;j++)if(d[j]===5)d[j]=0},'RLL:MISSING'],
  [d=>d[0]=1,'LUL:GRID_EDGE_CONTACT'],
  [d=>d[4+12*(2+10*2)]=3,'CROSS_BILATERAL_FACE_CONTACT'],
  [d=>{for(let j=0;j<d.length;j++)d[j]=[0,3,4,1,2,5][d[j]]},'BILATERAL_CENTROID_ORDER_CONFLICT']]){
  const copy=labels.slice(0);edit(new Uint8Array(copy,352));const r=await inspect(ct,copy);
  assert.equal(r.state,'LOBE_QA_BLOCKED');assert.ok(r.lobar.flags.includes(flag),r.lobar.flags.join(','));
  assert.throws(()=>B.volumeScenario(r,{}));
 }
});
test('explicit independent functional assumption maps counts, not mask ml, to all five DT07 regions',async()=>{
 const {ct,labels}=fixture(),r=await inspect(ct,labels),a={basis:'INDEPENDENT_ASSUMED_TOTAL_RESTING_GAS_VOLUME',value:3500,unit:'mL'};
 assert.throws(()=>B.volumeScenario(r,{...a,unit:'L'}));assert.throws(()=>B.volumeScenario(r,{...a,value:1}));
 const s=B.volumeScenario(r,a);
 assert.deepEqual(s.mapping.regional.volume_L,[.35,.525,.7,.875,1.05]);
 close(s.lobes.reduce((a,r)=>a+r.assumed_resting_gas_ml,0),3500);
 assert.equal(s.solver_input.origin,'SYNTHETIC');assert.equal(s.clinical_validated,false);
 assert.equal(s.provenance.ct_sha256,r.ct_sha256);assert.deepEqual(s.mapping.regional.airway,[1,1,1,1,1]);assert.deepEqual(s.mapping.regional.vascular,[1,1,1,1,1]);
 const x=structuredClone(r);x.lobar.lobes[0].fraction=.9;assert.throws(()=>B.volumeScenario(x,a));
});
test('conditional profile executes existing conservative solver without altering equations',async()=>{
 const {ct,labels}=fixture(),r=await inspect(ct,labels);
 const s=B.runVolumeScenario(r,{basis:'INDEPENDENT_ASSUMED_TOTAL_RESTING_GAS_VOLUME',value:3500,unit:'mL'});
 assert.equal(s.prediction.lobes.length,5);
 for(const a of [s.prediction.audit,s.prediction.coarseAudit])assert.ok(a.max_blood_volume_residual_ml<1e-6&&Math.max(...a.max_species_residual_ml)<1e-6);
});
