/* C.05: local independent-reference comparisons. No clinical certification,
 * implicit registration, fitted alignment, or source-data mutation. */
(function(root,factory){const api=factory(root);if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoValidation=api;})(globalThis,function(root){
"use strict";
const lobes=["LUL","LLL","RUL","RML","RLL"],regions=["Whole lung",...lobes],hash=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x),finite=x=>typeof x==="number"&&Number.isFinite(x),vec=(x,n)=>Array.isArray(x)&&x.length===n&&x.every(finite),check=(ok,m)=>{if(!ok)throw Error(m);};
const sum=a=>a.reduce((s,v)=>s+v,0),fmt=x=>x===null?"Unavailable":String(x),MAX_VOXELS=64000000,MAX_MASK_BYTES=4*MAX_VOXELS+1048576,MAX_JSON=16000000;
const metrics=Object.freeze({
 "breath_period":{label:"Breath period",unit:"s",regional:false},
 "gas_excursion":{label:"Modeled gas-volume excursion",unit:"mL",regional:true},
 "inspired_volume":{label:"Integrated inspired source-basis gas volume",unit:"mL",regional:true},
 "expired_volume":{label:"Integrated expired source-basis gas volume",unit:"mL",regional:true},
 "mean_perfusion":{label:"Mean pulmonary perfusion",unit:"L/min",regional:true},
 "oxygen_uptake":{label:"Oxygen uptake (model gas basis)",unit:"mL/min",regional:true},
 "carbon_dioxide_release":{label:"Carbon dioxide release (model gas basis)",unit:"mL/min",regional:true},
 "equivalent_arterial_PO2":{label:"Equivalent model arterial oxygen pressure",unit:"mmHg",regional:false},
 "equivalent_arterial_saturation":{label:"Equivalent model arterial saturation",unit:"fraction",regional:false}
});
const modes=["mask","landmarks","flow","scalar"],relations=["held-out-declared","calibration-or-input","unmatched-or-unknown","manufactured"];
function text(x,max=180){return typeof x==="string"&&x.trim()===x&&x.length>0&&x.length<=max&&!/[\x00-\x1f\x7f]/.test(x);}
function protocol(raw){
 check(raw&&modes.includes(raw.mode)&&text(raw.dataset)&&text(raw.reference_method,300)&&text(raw.research_id)&&relations.includes(raw.relationship)&&raw.approved===true&&raw.compatibility_reviewed===true,"Complete the research protocol and approvals");
 const p={schema:"pulmo.validation-protocol/1",mode:raw.mode,dataset:raw.dataset,research_id:raw.research_id,reference_method:raw.reference_method,relationship:raw.relationship,approved:true,compatibility_reviewed:true};
 const num=(v,min,max)=>finite(v)&&v>=min&&v<=max;
 if(p.mode==="mask"){check(raw.minimum_dice===null||num(raw.minimum_dice,0,1),"Minimum Dice must be 0–1 or descriptive only");check(Array.isArray(raw.reference_labels)&&raw.reference_labels.length===5&&raw.reference_labels.every(v=>Number.isSafeInteger(v)&&v>0&&v<=2147483647)&&new Set(raw.reference_labels).size===5,"Enter five distinct positive reference labels");check(raw.expected_candidate_sha256===undefined||raw.expected_candidate_sha256===null||hash(raw.expected_candidate_sha256),"Expected candidate digest must be SHA-256");Object.assign(p,{minimum_dice:raw.minimum_dice,reference_labels:raw.reference_labels.slice(),candidate_labels:[1,2,3,4,5],expected_candidate_sha256:raw.expected_candidate_sha256??null,grid:"NIFTI1_SFORM_MM_SAME_GRID_NO_RESAMPLING"});}
 if(p.mode==="landmarks"){check(Number.isInteger(raw.frame_index)&&raw.frame_index>=0&&raw.frame_index<=200&&(raw.maximum_rmse_mm===null||num(raw.maximum_rmse_mm,0,1000)),"Declare an exact frame and optional RMS error tolerance");Object.assign(p,{frame_index:raw.frame_index,maximum_rmse_mm:raw.maximum_rmse_mm,coordinates:"RAS_MM"});}
 if(p.mode==="flow"){check(num(raw.source_start_s,-1e9,1e9)&&[1,-1].includes(raw.flow_sign)&&num(raw.maximum_reference_gap_s,.000001,120)&&num(raw.minimum_coverage_fraction,0.5,1)&&(raw.maximum_rmse_L_s===null||num(raw.maximum_rmse_L_s,0,100)),"Declare time origin, direction, gap, coverage and optional RMS tolerance");Object.assign(p,{source_start_s:raw.source_start_s,flow_sign:raw.flow_sign,maximum_reference_gap_s:raw.maximum_reference_gap_s,minimum_coverage_fraction:raw.minimum_coverage_fraction,maximum_rmse_L_s:raw.maximum_rmse_L_s,alignment:"DECLARED_NO_FITTING"});}
 if(p.mode==="scalar"){check(Object.hasOwn(metrics,raw.metric)&&regions.includes(raw.region)&&(metrics[raw.metric].regional||raw.region===regions[0])&&(raw.maximum_absolute_error===null||num(raw.maximum_absolute_error,0,1e7)),"Choose a defined endpoint, region and optional absolute tolerance");Object.assign(p,{metric:raw.metric,region:raw.region,unit:metrics[raw.metric].unit,maximum_absolute_error:raw.maximum_absolute_error});}
 return p;
}
async function digest(bytes){return Array.from(new Uint8Array(await root.crypto.subtle.digest("SHA-256",bytes)),x=>x.toString(16).padStart(2,"0")).join("");}
const encode=v=>new TextEncoder().encode(JSON.stringify(v));
function compareState(value,tol,lower=false){return value===null?"UNAVAILABLE":tol===null?"DESCRIPTIVE_ONLY":(lower?value>=tol:value<=tol)?"WITHIN_DECLARED_RESEARCH_TOLERANCE":"OUTSIDE_DECLARED_RESEARCH_TOLERANCE";}
function source(s){check(hash(s?.ct_sha256)&&hash(s?.respiration_sha256)&&hash(s?.lobes_mask_sha256)&&(s.cardiopulmonary_sha256===null||hash(s.cardiopulmonary_sha256)),"Missing candidate publication identifiers");return {ct_sha256:s.ct_sha256,respiration_sha256:s.respiration_sha256,lobes_mask_sha256:s.lobes_mask_sha256,cardiopulmonary_sha256:s.cardiopulmonary_sha256};}
function geometry(g){check(g?.frame==="RAS_MM"&&vec(g.knots_superior_mm,13)&&g.knots_superior_mm.every((v,i)=>!i||v>g.knots_superior_mm[i-1])&&vec(g.transverse_pivot_RA_mm,2)&&vec(g.acquisition_half_extent_RA_mm,2)&&g.acquisition_half_extent_RA_mm.every(v=>v>0),"Invalid source RAS geometry");return {frame:"RAS_MM",knots_superior_mm:g.knots_superior_mm.slice(),transverse_pivot_RA_mm:g.transverse_pivot_RA_mm.slice(),acquisition_half_extent_RA_mm:g.acquisition_half_extent_RA_mm.slice()};}
function deformation(m,g){check(vec(m?.axial_displacement_mm,13)&&finite(m.transverse_R_amplitude)&&finite(m.transverse_A_amplitude)&&m.transverse_R_amplitude>-1&&m.transverse_A_amplitude>-1&&m.axial_displacement_mm.every((v,i)=>!i||g.knots_superior_mm[i]+v>g.knots_superior_mm[i-1]+m.axial_displacement_mm[i-1]),"Invalid positive-Jacobian motion map");return {axial_displacement_mm:m.axial_displacement_mm.slice(),transverse_R_amplitude:m.transverse_R_amplitude,transverse_A_amplitude:m.transverse_A_amplitude};}
function frames(raw,g){check(Array.isArray(raw)&&raw.length>=41&&raw.length<=201,"Invalid candidate cycle");return raw.map((f,i)=>{check(finite(f.time_s)&&(!i?f.time_s===0:f.time_s>raw[i-1].time_s)&&f.time_s<=120&&vec(f.flow_L_s,5)&&vec(f.volume_ml,5)&&f.volume_ml.every(v=>v>0)&&finite(f.total_flow_L_s)&&Math.abs(sum(f.flow_L_s)-f.total_flow_L_s)<=1e-9,"Invalid candidate frame");if(i)check(f.volume_ml.every((v,j)=>Math.abs(v-raw[i-1].volume_ml[j]-1000*f.flow_L_s[j]*(f.time_s-raw[i-1].time_s))<=1e-6),"Candidate discrete volume mismatch");return {time_s:f.time_s,total_flow_L_s:f.total_flow_L_s,flow_L_s:f.flow_L_s.slice(),volume_ml:f.volume_ml.slice(),deformation:deformation(f.deformation,g)};});}
function endpointTable(f,gas){
 const period=f.at(-1).time_s,rows={};for(const [i,r] of regions.entries()){
  const volumes=f.map(x=>i?x.volume_ml[i-1]:sum(x.volume_ml)),flow=f.map(x=>i?x.flow_L_s[i-1]:x.total_flow_L_s),int=sign=>1000*sum(flow.slice(1).map((v,j)=>Math.max(0,sign*v)*(f[j+1].time_s-f[j].time_s)));
  rows[r]={gas_excursion:Math.max(...volumes)-Math.min(...volumes),inspired_volume:int(1),expired_volume:int(-1)};
  if(!i)rows[r].breath_period=period;
  if(gas){const a=i?gas.rows[i-1]:gas.totals;rows[r].mean_perfusion=i?a.mean_perfusion_L_min:a.mean_pulmonary_flow_L_min;rows[r].oxygen_uptake=a.O2_uptake_ml_min;rows[r].carbon_dioxide_release=a.CO2_release_ml_min;if(!i){rows[r].equivalent_arterial_PO2=a.equivalent_arterial_PO2_mmHg;rows[r].equivalent_arterial_saturation=a.equivalent_arterial_saturation_fraction;}}
 }
 return rows;
}
// Called only within an authorized result context after the existing numerical guards.
function makeCandidate(breath,functional,identity){
 check(breath?.schema==="pulmo.coupled-respiration-experiment/1"&&functional&&JSON.stringify(breath.lobes)===JSON.stringify(lobes)&&breath.ct_sha256===identity.ct_sha256&&breath.lobes_mask_sha256===identity.lobes_mask_sha256,"Expected verified coupled publication");
 const g=geometry(breath.source_geometry),f=frames(breath.last_cycle.frames,g),s=source(identity),gas=functional.gas&&s.cardiopulmonary_sha256?functional.gas:null;
 return {schema:"pulmo.validation-candidate/1",source:{...s,cardiopulmonary_sha256:gas?s.cardiopulmonary_sha256:null},geometry:g,frames:f,endpoints:endpointTable(f,gas),provenance:"EXTRACTED_IN_AUTHORIZED_VIEWER_NOT_SIGNED",clinical_validated:false};
}
function readCandidate(d){
 check(d?.schema==="pulmo.validation-candidate/1"&&d.clinical_validated===false&&["EXTRACTED_IN_AUTHORIZED_VIEWER_NOT_SIGNED","MANUFACTURED_TEST_ONLY"].includes(d.provenance),"Expected PulmoSIMU validation candidate export");const s=source(d.source),g=geometry(d.geometry),f=frames(d.frames,g),e=endpointTable(f,null);
 for(const r of regions){const row=d.endpoints?.[r];check(row&&Object.entries(e[r]).every(([k,v])=>finite(row[k])&&Math.abs(v-row[k])<=1e-8*Math.max(1,Math.abs(v))),"Candidate derived endpoint mismatch");for(const [k,v] of Object.entries(row)){check(Object.hasOwn(metrics,k)&&(metrics[k].regional||r===regions[0])&&finite(v)&&v>=0&&(k!=="equivalent_arterial_saturation"||v<=1),"Invalid candidate cycle endpoint");if(!Object.hasOwn(e[r],k)){check(s.cardiopulmonary_sha256!==null&&["mean_perfusion","oxygen_uptake","carbon_dioxide_release","equivalent_arterial_PO2","equivalent_arterial_saturation"].includes(k),"Unlinked gas endpoint");e[r][k]=v;}}}
 if(s.cardiopulmonary_sha256){for(const k of ["mean_perfusion","oxygen_uptake","carbon_dioxide_release"])check(regions.every(r=>finite(e[r][k]))&&Math.abs(sum(lobes.map(r=>e[r][k]))-e[regions[0]][k])<=1e-7*Math.max(1,e[regions[0]][k]),"Candidate gas endpoint totals inconsistent");check(finite(e[regions[0]].equivalent_arterial_PO2)&&finite(e[regions[0]].equivalent_arterial_saturation),"Missing equivalent arterial endpoints");}
 return {source:s,geometry:g,frames:f,endpoints:e,provenance:d.provenance};
}
function stats(errors){check(errors.length>0&&errors.every(finite),"No finite matched observations");const mean=sum(errors)/errors.length,ordered=errors.map(Math.abs).sort((a,b)=>a-b);const out={samples:errors.length,bias:mean,mae:sum(ordered)/ordered.length,rmse:Math.sqrt(sum(errors.map(e=>e*e))/errors.length),p95_absolute:ordered[Math.ceil(.95*ordered.length)-1],max_absolute:ordered.at(-1)};check(Object.values(out).every(finite),"Comparison statistic overflow");return out;}
function mapPoint(p,g,m){
 const k=g.knots_superior_mm,z=p[2],pivot=g.transverse_pivot_RA_mm,half=g.acquisition_half_extent_RA_mm;
 check(vec(p,3)&&z>=k[0]&&z<=k.at(-1)&&Math.abs(p[0]-pivot[0])<=half[0]+1e-6&&Math.abs(p[1]-pivot[1])<=half[1]+1e-6,"Source landmark outside published acquisition envelope");
 let i=0;while(i<k.length-2&&z>k[i+1])i++;const a=(z-k[i])/(k[i+1]-k[i]),t=(k.at(-1)-z)/(k.at(-1)-k[0]),u=m.axial_displacement_mm;
 return [p[0]+(p[0]-pivot[0])*m.transverse_R_amplitude*t,p[1]+(p[1]-pivot[1])*m.transverse_A_amplitude*t,z+u[i]*(1-a)+u[i+1]*a];
}
function landmarks(c,ref,p){
 check(ref?.schema==="pulmo.validation-landmarks/1"&&ref.coordinates==="RAS_MM"&&ref.source_ct_sha256===c.source.ct_sha256&&ref.frame_index===p.frame_index&&c.frames[p.frame_index]&&finite(ref.frame_time_s)&&Math.abs(ref.frame_time_s-c.frames[p.frame_index].time_s)<=1e-8,"Landmarks must match source CT, RAS coordinates and exact protocol frame");
 check(Array.isArray(ref.points)&&ref.points.length>=3&&ref.points.length<=20000,"Expected 3–20,000 paired landmarks");
 const seen=new Set(),m=c.frames[p.frame_index].deformation,rows=ref.points.map(x=>{check(text(x.id,64)&&!seen.has(x.id)&&vec(x.source_ras_mm,3)&&vec(x.observed_ras_mm,3)&&x.observed_ras_mm.every(v=>Math.abs(v)<=100000),"Invalid or duplicate landmark");seen.add(x.id);const predicted=mapPoint(x.source_ras_mm,c.geometry,m),delta=predicted.map((v,i)=>v-x.observed_ras_mm[i]);return {id:x.id,source_ras_mm:x.source_ras_mm,observed_ras_mm:x.observed_ras_mm,predicted_ras_mm:predicted,error_mm:Math.hypot(...delta),unwarped_error_mm:Math.hypot(...x.source_ras_mm.map((v,i)=>v-x.observed_ras_mm[i]))};});
 const distanceStats=errors=>{const {bias,mae,...r}=stats(errors);return {...r,mean_distance:mae};},result=distanceStats(rows.map(v=>v.error_mm));return {unit:"mm",frame_index:p.frame_index,frame_time_s:ref.frame_time_s,metrics:result,unwarped_reference:distanceStats(rows.map(v=>v.unwarped_error_mm)),state:compareState(result.rmse,p.maximum_rmse_mm),rows};
}
function flow(c,record,p){
 check(record?.schema==="pulmo.measured-cpap/1"&&Array.isArray(record.values?.time)&&Array.isArray(record.values?.flow),"Expected processed CPAP reference recording");const times=record.values.time,values=record.values.flow,f=c.frames,T=f.at(-1).time_s;check(times.length===values.length&&times.length>=3&&times.length<=200000&&times.every((v,i)=>finite(v)&&(!i||v>times[i-1]))&&values.every(v=>v===null||finite(v)),"Invalid observed time grid");
 const rows=[];let j=0,eligible=0,missing=0;
 for(let i=0;i<times.length;i++){const t=times[i]-p.source_start_s;if(t<0||t>T)continue;eligible++;if(values[i]===null){missing++;continue;}while(j<f.length-2&&f[j+1].time_s<t)j++;const a=f[j],b=f[j+1],fraction=(t-a.time_s)/(b.time_s-a.time_s),observed=values[i]*p.flow_sign,predicted=a.total_flow_L_s+(b.total_flow_L_s-a.total_flow_L_s)*fraction;rows.push({time_s:t,observed_L_s:observed,predicted_L_s:predicted,residual_L_s:predicted-observed});}
 check(rows.length>=3,"Fewer than three matching samples");let gap=0;for(let i=1;i<rows.length;i++)gap=Math.max(gap,rows[i].time_s-rows[i-1].time_s);const coverage=(rows.at(-1).time_s-rows[0].time_s)/T,observedFraction=rows.length/eligible;
 check(coverage+1e-9>=p.minimum_coverage_fraction&&observedFraction+1e-9>=p.minimum_coverage_fraction&&gap<=p.maximum_reference_gap_s+1e-9,"Insufficient observed coverage or gap exceeds declared limit");
 const result=stats(rows.map(v=>v.residual_L_s));return {unit:"L/s",metrics:result,coverage_fraction:coverage,observed_sample_fraction:observedFraction,missing_samples:missing,outside_cycle:times.length-eligible,max_observed_gap_s:gap,state:compareState(result.rmse,p.maximum_rmse_L_s),rows};
}
function scalar(c,ref,p){
 check(ref?.schema==="pulmo.validation-observation/1"&&ref.metric===p.metric&&ref.region===p.region&&ref.unit===p.unit&&finite(ref.value)&&ref.value>=0&&(p.metric!=="equivalent_arterial_saturation"||ref.value<=1),"Reference metric, region, unit or value does not match protocol");
 const prediction=c.endpoints[p.region]?.[p.metric];check(finite(prediction),"Endpoint unavailable in candidate; no value substituted");
 const residual=prediction-ref.value;return {metric:p.metric,region:p.region,unit:p.unit,observed:ref.value,predicted:prediction,residual,absolute_error:Math.abs(residual),relative_error:ref.value===0?null:residual/ref.value,state:compareState(Math.abs(residual),p.maximum_absolute_error)};
}
function determinant(a){return a[0]*(a[5]*a[10]-a[6]*a[9])-a[1]*(a[4]*a[10]-a[6]*a[8])+a[2]*(a[4]*a[9]-a[5]*a[8]);}
// Strict, single-file NIfTI-1 integer label masks in explicit millimetre sform.
function nifti(buffer){
 const bytes=buffer instanceof Uint8Array?buffer:new Uint8Array(buffer);check(bytes.byteLength>=352&&bytes.byteLength<=MAX_MASK_BYTES,"NIfTI byte budget or header invalid");const d=new DataView(bytes.buffer,bytes.byteOffset,bytes.byteLength),le=d.getInt32(0,true)===348;
 check(le||d.getInt32(0,false)===348,"Expected NIfTI-1 header");const i16=o=>d.getInt16(o,le),f32=o=>d.getFloat32(o,le);
 check(bytes[344]===110&&bytes[345]===43&&bytes[346]===49&&bytes[347]===0&&i16(40)===3,"Expected single-file 3D NIfTI-1");const shape=[i16(42),i16(44),i16(46)],n=shape.reduce((x,v)=>x*v,1);
 check(shape.every(v=>v>0)&&Number.isSafeInteger(n)&&n<=MAX_VOXELS,"Mask voxel budget exceeded");
 const types={2:[1,"getUint8"],4:[2,"getInt16"],512:[2,"getUint16"],8:[4,"getInt32"],768:[4,"getUint32"]},type=types[i16(70)],offset=f32(108);
 check(type&&i16(72)===type[0]*8&&Number.isInteger(offset)&&offset>=352&&offset+n*type[0]===bytes.byteLength&&[0,1].includes(f32(112))&&f32(116)===0,"Require unscaled integer label data and complete exact payload");
 check((bytes[123]&7)===2&&i16(254)>0,"Explicit millimetre sform required (no inferred qform or unit)");
 const affine=Array.from({length:12},(_,i)=>f32(280+4*i)),det=determinant(affine);check(affine.every(v=>finite(v)&&Math.abs(v)<=1e6)&&finite(det)&&Math.abs(det)>1e-9,"Invalid physical affine");
 return {shape,n,affine,voxel_ml:Math.abs(det)/1000,label:i=>d[type[1]](offset+i*type[0],le)};
}
async function readFile(file,max=MAX_JSON,gzip=false){
 check(file&&file.size>0&&file.size<=max,"Select a nonempty file within the byte limit");const raw=new Uint8Array(await file.arrayBuffer()),sha256=await digest(raw);
 if(!gzip||raw[0]!==31||raw[1]!==139)return {bytes:raw,sha256};
 check(typeof DecompressionStream==="function","Gzip unavailable; use uncompressed .nii");const reader=new Blob([raw]).stream().pipeThrough(new DecompressionStream("gzip")).getReader(),chunks=[];let n=0;
 try{while(true){const {done,value}=await reader.read();if(done)break;n+=value.byteLength;check(n<=MAX_MASK_BYTES,"Decompressed mask exceeds byte budget");chunks.push(value);}}catch(e){await reader.cancel();throw e;}
 const bytes=new Uint8Array(n);let i=0;for(const c of chunks){bytes.set(c,i);i+=c.byteLength;}return {bytes,sha256};
}
function mask(a,b,p){
 check(a.n===b.n&&a.shape.every((v,i)=>v===b.shape[i])&&a.affine.every((v,i)=>Math.abs(v-b.affine[i])<=1e-5),"Mask shape or sform mismatch; no automatic registration/resampling");
 const mapping=new Map([[0,0],...p.reference_labels.map((v,i)=>[v,i+1])]),conf=Array.from({length:6},()=>Array(6).fill(0)),ca=Array.from({length:6},()=>[0,0,0]),cb=Array.from({length:6},()=>[0,0,0]),nx=a.shape[0],ny=a.shape[1];
 for(let i=0;i<a.n;i++){const x=a.label(i),y=mapping.get(b.label(i));check(Number.isInteger(x)&&x>=0&&x<=5&&y!==undefined,"Unexpected label; explicit background and five-lobe mapping required");conf[y][x]++;if(x||y){const ix=i%nx,iy=Math.floor(i/nx)%ny,iz=Math.floor(i/(nx*ny));if(x){ca[x][0]+=ix;ca[x][1]+=iy;ca[x][2]+=iz;}if(y){cb[y][0]+=ix;cb[y][1]+=iy;cb[y][2]+=iz;}}}
 const center=(v,n)=>[0,1,2].map(j=>a.affine[j*4+3]+sum(v.map((x,k)=>a.affine[j*4+k]*x/n)));
 const rows=lobes.map((l,i)=>{const j=i+1,tp=conf[j][j],prediction=sum(conf.map(r=>r[j])),reference=sum(conf[j]),union=prediction+reference-tp,dice=prediction+reference?2*tp/(prediction+reference):null;return {lobe:l,predicted_voxels:prediction,reference_voxels:reference,true_positive:tp,false_positive:prediction-tp,false_negative:reference-tp,dice,jaccard:union?tp/union:null,predicted_ml:prediction*a.voxel_ml,reference_ml:reference*a.voxel_ml,volume_bias_ml:(prediction-reference)*a.voxel_ml,centroid_error_mm:prediction&&reference?Math.hypot(...center(ca[j],prediction).map((v,k)=>v-center(cb[j],reference)[k])):null,state:compareState(dice,p.minimum_dice,true)};});
 check(rows.some(r=>r.predicted_voxels)&&rows.some(r=>r.reference_voxels),"Empty lung label volume");
 // Both-empty lobes remain unavailable; cannot meet a five-lobe threshold.
 const state=rows.some(r=>r.state==="OUTSIDE_DECLARED_RESEARCH_TOLERANCE")?"OUTSIDE_DECLARED_RESEARCH_TOLERANCE":rows.some(r=>r.state==="UNAVAILABLE"||!r.reference_voxels||!r.predicted_voxels)?"INCOMPLETE_LOBAR_COVERAGE":p.minimum_dice===null?"DESCRIPTIVE_ONLY":"WITHIN_DECLARED_RESEARCH_TOLERANCE";
 return {shape:a.shape,affine_sform_mm:a.affine,voxel_ml:a.voxel_ml,confusion_reference_rows_candidate_columns:conf,label_order:["Background",...lobes],rows,state,macro_dice:rows.every(r=>r.dice!==null)?sum(rows.map(r=>r.dice))/5:null};
}
async function report(p,inputs,result,identity=null){
 check(hash(inputs?.candidate_sha256)&&hash(inputs?.reference_sha256),"Exact input file digests required");check(p.mode!=="mask"||!p.expected_candidate_sha256||p.expected_candidate_sha256===inputs.candidate_sha256,"Candidate mask SHA-256 differs from locked protocol");
 return {schema:"pulmo.local-validation-report/1",protocol:p,protocol_sha256:await digest(encode(p)),inputs,model_publication_identifiers:identity,results:result,review:"PENDING_INDEPENDENT_EXPERT_REVIEW",reference_independence_verified:false,source_authenticity_verified:false,detached_model_publication_verified:false,clinical_validated:false,limitations:["Operator-declared protocol and data relationship; hashes establish file identity, not authenticity or independent review.","Research tolerance is not a clinical acceptance threshold. No calibration, registration or extrapolation performed.","One comparison is not external-cohort validation. Mask overlap cannot establish branch or fissure accuracy; landmark evaluation is sparse; physiological compatibility must be established separately."]};
}
return Object.freeze({lobes,regions,metrics,protocol,digest,encode,makeCandidate,readCandidate,landmarks,flow,scalar,nifti,mask,readFile,report,MAX_MASK_BYTES,MAX_JSON,stats});
});
