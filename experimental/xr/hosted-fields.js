/* INT04A: source-coordinate numerical sample validation.
 * No interpolation, generated physiological values, or clinical authorization.
 */
(function(root){"use strict";
const hash=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x);
const definitions=Object.freeze({
 fluid_fem:{file:"stokes-fields.npz",fields:[["Pressure","Pa","nodes"],["Speed","m/s","nodes"]]},
 transient_fem:{file:"transient-fem-fields.npz",fields:[["Pressure","Pa","nodes"],["Speed","m/s","nodes"]]},
 linear_solid:{file:"elastic-fields.npz",fields:[["Displacement","mm","nodes"],["Von Mises stress","Pa","element centroids"]]},
 hyperelastic_solid:{file:"hyperelastic-fields.npz",fields:[["Displacement","mm","nodes"],["Von Mises stress","Pa","element centroids"]]},
 coupled_fsi:{file:"coupled-fields.npz",fields:[["Fluid pressure","Pa","nodes"],["Fluid speed","m/s","nodes"],["Solid displacement","mm","nodes"]]}
});
function validate(data,asset,inventory){
 const d=definitions[data?.mode];
 if(!d||data.schema!=="pulmo.hosted-field-review/1"||data.review!=="PENDING"||data.clinical_navigation_allowed!==false||data.coordinate_units!=="mm"||data.source_asset!==d.file||!hash(data.source_sha256)||asset?.name!=="field-review.json"||!hash(asset.group)||!hash(asset.sha256))throw Error("Unsupported numerical field provenance");
 const sources=inventory.filter(a=>a.group===asset.group&&a.name===d.file&&a.sha256===data.source_sha256);
 if(sources.length!==1)throw Error("Unique solver result identity required");
 if(!Array.isArray(data.fields)||data.fields.length!==d.fields.length)throw Error("Unexpected field inventory");
 const fields=data.fields.map((f,i)=>{
  const [quantity,unit,location]=d.fields[i],p=f.positions_RAS_mm,v=f.values,r=f.range;
  if(f.quantity!==quantity||f.unit!==unit||f.location!==location||!Array.isArray(p)||!Array.isArray(v)||p.length<1||p.length>20000||p.length!==v.length||f.sample_count!==v.length||!Array.isArray(r)||r.length!==2||!r.every(Number.isFinite)||r[0]>r[1])throw Error("Invalid numerical field structure");
  if(data.mode==="transient_fem"?(!Number.isFinite(f.time_s)||f.time_s<0):f.time_s!==null)throw Error("Invalid solved time");
  let lo=Infinity,hi=-Infinity;
  for(let j=0;j<v.length;j++){if(!Array.isArray(p[j])||p[j].length!==3||!p[j].every(x=>Number.isFinite(x)&&Math.abs(x)<=10000)||!Number.isFinite(v[j])||(quantity!=="Pressure"&&quantity!=="Fluid pressure"&&v[j]<0))throw Error("Invalid numerical sample");lo=Math.min(lo,v[j]);hi=Math.max(hi,v[j]);}
  if(lo!==r[0]||hi!==r[1])throw Error("Numerical range mismatch");
  return Object.freeze({quantity,unit,location,time_s:f.time_s,range:Object.freeze([lo,hi]),positions_RAS_mm:Object.freeze(p.map(q=>Object.freeze(q.slice()))),values:Object.freeze(v.slice()),sample_count:v.length});
 });
 if(data.mode==="transient_fem"&&fields.some(f=>f.time_s!==fields[0].time_s))throw Error("Inconsistent solved time");
 const temporal=validateTemporal(data,fields);
 return Object.freeze({schema:"pulmo.validated-field-review/1",temporal,mode:data.mode,experimentId:asset.group,fieldAssetSha256:asset.sha256,solverAssetSha256:data.source_sha256,fields:Object.freeze(fields),clinicalValidated:false,spatialOverlayAllowed:false});
}
function validateTemporal(data,fields){
 if(data.temporal===undefined)return null;
 const t=data.temporal,n=fields[0].sample_count;
 if(data.mode!=="transient_fem"||t?.schema!=="pulmo.hosted-field-time/1"||t.interpolation!==false||!Number.isSafeInteger(t.solved_count)||t.solved_count<1||!Array.isArray(t.indices)||!Array.isArray(t.times_s)||!Array.isArray(t.pressure_Pa)||!Array.isArray(t.speed_m_s))throw Error("Invalid solved history");
 const count=t.indices.length;
 if(count<1||count>12||count>t.solved_count||count*2*n>100000||t.indices[0]!==0||t.indices[count-1]!==t.solved_count-1||[t.times_s,t.pressure_Pa,t.speed_m_s].some(x=>x.length!==count)||fields[1].sample_count!==n||fields[0].positions_RAS_mm.some((p,i)=>p.some((x,k)=>x!==fields[1].positions_RAS_mm[i][k])))throw Error("Invalid time snapshot dimensions");
 for(let i=0;i<count;i++)if(!Number.isSafeInteger(t.indices[i])||t.indices[i]<0||!Number.isFinite(t.times_s[i])||t.times_s[i]<0||(i>0&&(t.indices[i]<=t.indices[i-1]||t.times_s[i]<=t.times_s[i-1])))throw Error("Invalid solved time sequence");
 if(t.times_s[count-1]!==fields[0].time_s)throw Error("Final time mismatch");
 const series=[t.pressure_Pa,t.speed_m_s].map((rows,j)=>{let lo=Infinity,hi=-Infinity;const values=rows.map(row=>{if(!Array.isArray(row)||row.length!==n)throw Error("Invalid history sample count");for(const v of row){if(!Number.isFinite(v)||(j===1&&v<0))throw Error("Invalid history sample");lo=Math.min(lo,v);hi=Math.max(hi,v);}return Object.freeze(row.slice());});if(values[count-1].some((v,i)=>v!==fields[j].values[i]))throw Error("Final snapshot mismatch");return Object.freeze({values:Object.freeze(values),range:Object.freeze([lo,hi])});});
 return Object.freeze({solvedCount:t.solved_count,indices:Object.freeze(t.indices.slice()),times:Object.freeze(t.times_s.slice()),series:Object.freeze(series),interpolation:false});
}
function mapSamples(review,index,frame){
 if(!frame||frame.declaredFrameConsistent!==true||!frame.sourceGeometryRegistrationVerified||!frame.fieldOverlayAllowed||review.spatialOverlayAllowed!==true)throw Error("Scientific overlay registration not established");
 const f=review.fields[index];if(!f)throw Error("Unknown field");return f.positions_RAS_mm.map(p=>root.PulmoHostedSpatialFrame.point(frame.modelFromRAS,p));
}
function lineage(review,publication,inventory){
 const req=publication?.request,files=publication?.assets;
 const unique=(group,name)=>{const a=inventory.filter(x=>x.group===group&&x.name===name);if(a.length!==1)throw Error("Missing unique provenance artifact: "+name);return a[0];};
 const receipt=unique("anatomy","anatomy-receipt.json"),pub=unique(review.experimentId,"publication.json"),field=unique(review.experimentId,"field-review.json"),solver=unique(review.experimentId,definitions[review.mode].file);
 if(publication?.schema!=="pulmo.hosted-publication/1"||publication.experiment_id!==review.experimentId||req?.schema!=="pulmo.hosted-experiment-request/1"||req.mode!==review.mode||req.review_attested!==true||req.anatomy_receipt_sha256!==receipt.sha256||!hash(req.parent_sha256)||field.sha256!==review.fieldAssetSha256||solver.sha256!==review.solverAssetSha256)throw Error("Experiment anatomy lineage mismatch");
 for(const a of [field,solver])if(files?.[a.name]?.sha256!==a.sha256||files[a.name].bytes!==a.bytes)throw Error("Publication artifact mismatch");
 const parents=inventory.filter(a=>a.sha256===req.parent_sha256&&a.group===(req.parent_experiment_id??"anatomy")&&a.name===(["fluid_fem","transient_fem"].includes(review.mode)?"domain/domain.json":"coupled-preparation.json"));
 if(parents.length!==1)throw Error("Experiment parent identity mismatch");
 return Object.freeze({...review,publicationSha256:pub.sha256,anatomyReceiptSha256:receipt.sha256,parentSha256:req.parent_sha256,lineageVerified:true,spatialOverlayAllowed:false});
}
root.PulmoHostedFields=Object.freeze({validate,mapSamples,lineage});
if(typeof module!=="undefined")module.exports=root.PulmoHostedFields;
})(globalThis);
