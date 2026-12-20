const {test,before}=require("node:test"),assert=require("node:assert/strict"),{fixture}=require("./ll-functional-fixture.cjs");let V,F;
before(async()=>{await import("../../experimental/anatomy/hosted-validation.js");await import("../../experimental/anatomy/hosted-functional-physiology.js");V=globalThis.PulmoValidation;F=globalThis.PulmoFunctionalPhysiology;});
const base={dataset:"Manufactured",research_id:"case-test",reference_method:"Known artificial measurements",relationship:"manufactured",approved:true,compatibility_reviewed:true};
const near=(a,b,t=1e-8)=>assert.ok(Math.abs(a-b)<t,`${a} != ${b}`);
function model(){
 const {b,c}=fixture(),k=Array.from({length:13},(_,i)=>10*i);b.lobes_mask_sha256="b".repeat(64);b.source_geometry={frame:"RAS_MM",knots_superior_mm:k,transverse_pivot_RA_mm:[0,0],acquisition_half_extent_RA_mm:[100,100]};
 for(const [i,f] of b.last_cycle.frames.entries()){const q=(1-Math.cos(2*Math.PI*i/40))/2;f.deformation={axial_displacement_mm:k.map(z=>-.05*q*(120-z)),transverse_R_amplitude:.1*q,transverse_A_amplitude:.05*q};}
 const s={ct_sha256:b.ct_sha256,lobes_mask_sha256:b.lobes_mask_sha256,respiration_sha256:"c".repeat(64),cardiopulmonary_sha256:"d".repeat(64)};
 const functional=F.build(b,c);assert.ok(functional.gas);return V.makeCandidate(b,functional,s);
}
function nii(labels,{shape=[5,2,2],affine=[2,0,0,10,0,3,0,20,0,0,4,30],le=true,type=2}={}){
 const width=type===2?1:2,bytes=new Uint8Array(352+labels.length*width),d=new DataView(bytes.buffer);d.setInt32(0,348,le);[3,...shape,1,1,1,1].forEach((v,i)=>d.setInt16(40+2*i,v,le));d.setInt16(70,type,le);d.setInt16(72,width*8,le);d.setFloat32(108,352,le);d.setFloat32(112,1,le);bytes[123]=2;d.setInt16(254,1,le);affine.forEach((v,i)=>d.setFloat32(280+4*i,v,le));bytes.set([110,43,49,0],344);labels.forEach((v,i)=>width===1?d.setUint8(352+i,v):d.setUint16(352+i*width,v,le));return bytes;
}
test("C05 protocol requires explicit permissions, method, relationship and predeclared settings",()=>{
 const raw={...base,mode:"mask",reference_labels:[1,2,3,4,5],minimum_dice:null};assert.equal(V.protocol(raw).minimum_dice,null);
 assert.throws(()=>V.protocol({...raw,approved:false}),/approval/);assert.throws(()=>V.protocol({...raw,reference_labels:[1,1,3,4,5]}),/distinct/);assert.throws(()=>V.protocol({...raw,minimum_dice:1.1}),/Dice/);assert.throws(()=>V.protocol({...base,mode:"flow",source_start_s:null,flow_sign:1,maximum_reference_gap_s:.2,minimum_coverage_fraction:1,maximum_rmse_L_s:null}),/origin/);
});
test("C05 full-native voxel overlap, label translation, physical volume and centroid",()=>{
 const a=Array.from({length:20},(_,i)=>i%5+1),ref=a.map(x=>10*x);ref[0]=20;
 const p=V.protocol({...base,mode:"mask",reference_labels:[10,20,30,40,50],minimum_dice:.85}),r=V.mask(V.nifti(nii(a)),V.nifti(nii(ref,{le:false,type:512})),p);
 assert.equal(r.rows[0].true_positive,3);assert.equal(r.rows[0].false_positive,1);near(r.rows[0].dice,6/7);near(r.rows[0].jaccard,.75);near(r.rows[0].volume_bias_ml,.024);near(r.rows[0].centroid_error_mm,Math.hypot(.5,2/3));near(r.rows[1].dice,8/9);assert.equal(r.confusion_reference_rows_candidate_columns[2][1],1);assert.equal(r.state,"WITHIN_DECLARED_RESEARCH_TOLERANCE");
 const strict=V.protocol({...p,minimum_dice:.9});assert.equal(V.mask(V.nifti(nii(a)),V.nifti(nii(ref)),strict).state,"OUTSIDE_DECLARED_RESEARCH_TOLERANCE");
});
test("C05 NIfTI rejects misalignment, missing sform, wrong labels, truncation and empty lobe coverage",()=>{
 const a=Array.from({length:20},(_,i)=>i%5+1),p=V.protocol({...base,mode:"mask",reference_labels:[1,2,3,4,5],minimum_dice:.8}),n=V.nifti(nii(a));
 assert.throws(()=>V.mask(n,V.nifti(nii(a,{affine:[2,0,0,11,0,3,0,20,0,0,4,30]})),p),/sform mismatch/);
 const bad=nii(a);new DataView(bad.buffer).setInt16(254,0,true);assert.throws(()=>V.nifti(bad),/sform/);assert.throws(()=>V.nifti(nii(a).slice(0,-1)),/payload/);assert.throws(()=>V.mask(n,V.nifti(nii(a.map(x=>x===1?9:x))),p),/Unexpected label/);
 const missing=V.nifti(nii(a.map(x=>x===5?0:x))),r=V.mask(missing,missing,p);assert.equal(r.rows[4].dice,null);assert.equal(r.macro_dice,null);assert.equal(r.state,"INCOMPLETE_LOBAR_COVERAGE");
});
test("C05 candidate is exact paired frame extraction; rejects tampering and missing gas provenance",()=>{
 const c=model(),d=V.readCandidate(c);assert.equal(d.frames.length,41);assert.equal(d.endpoints["Whole lung"].breath_period,4);assert.ok(d.endpoints.LUL.mean_perfusion>0);
 const m=structuredClone(c);m.frames[1].volume_ml[0]+=1;assert.throws(()=>V.readCandidate(m),/discrete volume/);const n=structuredClone(c);n.endpoints.LUL.gas_excursion+=1;assert.throws(()=>V.readCandidate(n),/derived endpoint/);const x=structuredClone(c);x.source.cardiopulmonary_sha256=null;assert.throws(()=>V.readCandidate(x),/Unlinked gas/);
});
test("C05 landmark comparison uses exact physical map, independent unwarped comparator and rejects incorrect identity",()=>{
 const c=V.readCandidate(model()),p=V.protocol({...base,mode:"landmarks",frame_index:20,maximum_rmse_mm:1}),ref={schema:"pulmo.validation-landmarks/1",coordinates:"RAS_MM",source_ct_sha256:c.source.ct_sha256,frame_index:20,frame_time_s:2,points:[{id:"a",source_ras_mm:[0,0,0],observed_ras_mm:[0,0,-5]},{id:"b",source_ras_mm:[20,0,60],observed_ras_mm:[21,0,57]},{id:"c",source_ras_mm:[0,0,120],observed_ras_mm:[0,0,120]}]};
 const r=V.landmarks(c,ref,p);near(r.metrics.rmse,1/Math.sqrt(3));assert.ok(r.unwarped_reference.rmse>r.metrics.rmse);assert.equal(r.state,"WITHIN_DECLARED_RESEARCH_TOLERANCE");
 assert.throws(()=>V.landmarks(c,{...ref,frame_time_s:2.1},p),/exact protocol frame/);assert.throws(()=>V.landmarks(c,{...ref,source_ct_sha256:"e".repeat(64)},p),/source CT/);assert.throws(()=>V.landmarks(c,{...ref,points:[...ref.points,ref.points[0]]},p),/duplicate/);
});
test("C05 flow comparison retains exact residuals, sign, coverage and rejects gaps",()=>{
 const c=V.readCandidate(model()),p=V.protocol({...base,mode:"flow",source_start_s:10,flow_sign:-1,maximum_reference_gap_s:.11,minimum_coverage_fraction:1,maximum_rmse_L_s:.02}),r={schema:"pulmo.measured-cpap/1",values:{time:c.frames.map(f=>10+f.time_s),flow:c.frames.map(f=>-f.total_flow_L_s-.01)}};
 const a=V.flow(c,r,p);near(a.metrics.rmse,.01);near(a.metrics.bias,-.01);assert.equal(a.metrics.samples,41);assert.equal(a.state,"WITHIN_DECLARED_RESEARCH_TOLERANCE");const gap=structuredClone(r);gap.values.flow[2]=null;assert.throws(()=>V.flow(c,gap,p),/coverage or gap/);assert.throws(()=>V.flow(c,r,{...p,source_start_s:11}),/coverage/);
});
test("C05 scalar requires exact endpoint, region, unit; no default or relative division by zero",()=>{
 const c=V.readCandidate(model()),p=V.protocol({...base,mode:"scalar",metric:"breath_period",region:"Whole lung",maximum_absolute_error:.2}),ref={schema:"pulmo.validation-observation/1",metric:"breath_period",region:"Whole lung",unit:"s",value:4.1};
 const r=V.scalar(c,ref,p);near(r.residual,-.1);assert.equal(r.state,"WITHIN_DECLARED_RESEARCH_TOLERANCE");assert.throws(()=>V.scalar(c,{...ref,unit:"ms"},p),/unit/);assert.equal(V.scalar(c,{...ref,value:0},p).relative_error,null);
});
test("C05 digest records exact inputs and cannot confer expert or clinical status",async()=>{
 const p=V.protocol({...base,mode:"mask",reference_labels:[1,2,3,4,5],minimum_dice:null});const inputs={candidate_sha256:await V.digest(V.encode([1,2,3])),reference_sha256:await V.digest(V.encode([1,2,4]))},r=await V.report(p,inputs,{state:"DESCRIPTIVE_ONLY"});
 assert.notEqual(inputs.candidate_sha256,inputs.reference_sha256);assert.equal(r.protocol_sha256,await V.digest(V.encode(p)));assert.equal(r.reference_independence_verified,false);assert.equal(r.detached_model_publication_verified,false);assert.equal(r.clinical_validated,false);assert.equal(r.review,"PENDING_INDEPENDENT_EXPERT_REVIEW");await assert.rejects(()=>V.report({...p,expected_candidate_sha256:"f".repeat(64)},inputs,{state:"DESCRIPTIVE_ONLY"}),/differs/);assert.throws(()=>V.stats([1e308,1e308]),/overflow/);
});
