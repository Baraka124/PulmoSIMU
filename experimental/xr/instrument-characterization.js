/* Experimental effective rigidity identification from independent static bench runs.
 * Fits compliance through the origin; data must be zeroed, signed, SI and in
 * the small-displacement/rotation regime. No clinical or sensor certification.
 */
(function(root){"use strict";
const finite=Number.isFinite,check=(v,m)=>{if(!v)throw Error(m);};
const str=v=>typeof v==="string"&&v.trim().length>=2&&v.length<=200;
const metrics=(rows,c)=>{const residuals=rows.map(r=>({...r,prediction:c*r.x,residual:r.y-c*r.x}));const n=rows.length;
 const rmse=Math.sqrt(residuals.reduce((s,r)=>s+r.residual**2,0)/n);
 return {count:n,rmse,maxAbsoluteError:Math.max(...residuals.map(r=>Math.abs(r.residual))),meanResidual:residuals.reduce((s,r)=>s+r.residual,0)/n,rows:residuals};};
function identify(input){
 check(input?.schema==="pulmo.instrument-characterization/1","Unsupported characterization schema");
 const p=input.provenance||{};
 check(["EXTERNAL_BENCH_REPORTED","MANUFACTURED_BENCHMARK"].includes(p.source)&&["deviceModel","instrumentId","fixtureId","sensorId","operator","measuredAt","method"].every(k=>str(p[k]))&&finite(Date.parse(p.measuredAt)),"Explicit bench provenance required");
 check(input.zeroed===true&&input.quasiStatic===true&&input.fixture==="CLAMPED_FREE"&&input.units==="SI","Zeroed quasi-static clamped-free SI data required");
 const limits=input.reviewLimits;
 check(limits&&finite(limits.bendingRmseM)&&limits.bendingRmseM>0&&finite(limits.torsionRmseRad)&&limits.torsionRmseRad>0&&finite(limits.bendingMaxErrorM)&&limits.bendingMaxErrorM>=limits.bendingRmseM&&finite(limits.torsionMaxErrorRad)&&limits.torsionMaxErrorRad>=limits.torsionRmseRad&&str(limits.rationale),"Explicit operator-defined review thresholds required");
 const trials=input.trials;
 check(Array.isArray(trials)&&trials.length>=4&&trials.length<=64,"Four to 64 separate trials required");
 const ids=new Set(),datasets={bending:{fit:[],holdout:[]},torsion:{fit:[],holdout:[]}};
 let sampleCount=0;
 for(const t of trials){
  check(str(t?.trialId)&&!ids.has(t.trialId),"Unique trial IDs required");ids.add(t.trialId);
  check(Object.hasOwn(datasets,t.kind)&&["fit","holdout"].includes(t.partition)&&finite(t.lengthM)&&t.lengthM>=.001&&t.lengthM<=2,"Invalid trial metadata");
  check(Array.isArray(t.samples)&&t.samples.length>=3&&t.samples.length<=1000,"Invalid trial sample count");
  sampleCount+=t.samples.length;check(sampleCount<=20000,"Sample budget exceeded");
  const L=t.lengthM;
  for(const [i,s] of t.samples.entries()){
   check(finite(s?.load)&&finite(s?.response)&&Math.abs(s.load)<=(t.kind==="bending"?100:10),"Invalid signed load or response");
   check(Math.abs(s.response)<=(t.kind==="bending"?.05*L:.1),"Measured response outside small-deformation regime");
   const x=s.load*(t.kind==="bending"?L**3/3:L);
   datasets[t.kind][t.partition].push({trialId:t.trialId,index:i,lengthM:L,load:s.load,x,y:s.response});
  }
 }
 function fit(kind){
  const {fit:train,holdout}=datasets[kind];
  for(const set of [train,holdout]){check(new Set(set.map(r=>r.trialId)).size>=1&&set.length>=3,"Separate fit and holdout trials required for "+kind);check(set.some(r=>r.load===0)&&set.some(r=>r.load>0)&&set.some(r=>r.load<0),"Zero and signed load coverage required for "+kind);}
  const xx=train.reduce((s,r)=>s+r.x*r.x,0),xy=train.reduce((s,r)=>s+r.x*r.y,0);
  check(xx>1e-24&&finite(xx)&&finite(xy)&&xy>0,"Unidentifiable/nonpositive compliance");
  const c=xy/xx,rigidity=1/c;
  check(finite(rigidity)&&rigidity>=1e-10&&rigidity<=100,"Rigidity outside numerical solver scope");
  // Every evaluated prediction must remain in the model's declared domain.
  for(const r of [...train,...holdout]){const y=c*r.x;check(Math.abs(y)<=(kind==="bending"?.05*r.lengthM:.1),"Prediction outside linear regime");if(kind==="bending")check(Math.abs(r.load*r.lengthM**2/(2*rigidity))<=.1,"Predicted slope outside linear regime");}
  const f=metrics(train,c),h=metrics(holdout,c);
  const rmse=kind==="bending"?limits.bendingRmseM:limits.torsionRmseRad,max=kind==="bending"?limits.bendingMaxErrorM:limits.torsionMaxErrorRad;
  const fitMaxLoad=Math.max(...train.map(r=>Math.abs(r.load))),fitMinLength=Math.min(...train.map(r=>r.lengthM)),fitMaxLength=Math.max(...train.map(r=>r.lengthM));
  const extrapolation=holdout.some(r=>Math.abs(r.load)>fitMaxLoad||r.lengthM<fitMinLength||r.lengthM>fitMaxLength);
  return {rigidityNm2:rigidity,compliancePerNm2:c,fit:f,holdout:h,holdoutOutsideFitDomain:extrapolation,
   thresholdsMet:f.rmse<=rmse&&f.maxAbsoluteError<=max&&h.rmse<=rmse&&h.maxAbsoluteError<=max&&!extrapolation,
   fitDomain:{maxAbsoluteLoad:fitMaxLoad,minLengthM:fitMinLength,maxLengthM:fitMaxLength}};
 }
 const bending=fit("bending"),torsion=fit("torsion");
 return {schema:"pulmo.instrument-characterization-report/1",provenance:{...p},reviewLimits:{...limits},bending,torsion,trialCount:ids.size,sampleCount,
 reviewStatus:bending.thresholdsMet&&torsion.thresholdsMet?"SUPPLIED_BENCH_THRESHOLDS_MET":"SUPPLIED_BENCH_THRESHOLDS_NOT_MET",
 sourceAuthenticated:false,independentMeasurementsVerified:false,calibrationVerified:false,clinicalValidated:false,patientSpecific:false,hardwareCommand:false,
 limitations:["Effective uniform linear rigidity only; no contact, friction, tendon actuation or tissue response.","Holdout separation is by supplied trial identifier, not independently authenticated acquisition.","Residuals are descriptive; no instrument uncertainty or clinical tolerance inferred."]};
}
function fixture(){
 const make=(kind,partition,scale)=>({trialId:kind+"-"+partition,kind,partition,lengthM:.1,samples:[-1,-.5,0,.5,1].map(k=>{const load=k*(kind==="bending"?.1:.001);return {load,response:(kind==="bending"?load*.1**3/(3*.02):load*.1/.03)*scale};})});
 return {schema:"pulmo.instrument-characterization/1",provenance:{source:"MANUFACTURED_BENCHMARK",deviceModel:"Mathematical fixture",instrumentId:"SYNTHETIC",fixtureId:"IDEAL_CLAMP",sensorId:"NONE",operator:"Numerical test",measuredAt:"2000-01-01T00:00:00Z",method:"Analytical linear equations, no measurements"},zeroed:true,quasiStatic:true,fixture:"CLAMPED_FREE",units:"SI",reviewLimits:{bendingRmseM:1e-6,bendingMaxErrorM:2e-6,torsionRmseRad:1e-6,torsionMaxErrorRad:2e-6,rationale:"Numerical fixture only; not physical acceptance tolerances"},trials:[make("bending","fit",1),make("bending","holdout",1),make("torsion","fit",1),make("torsion","holdout",1)]};
}
root.PulmoInstrumentCharacterization={identify,fixture};if(typeof module!=="undefined")module.exports=root.PulmoInstrumentCharacterization;
})(globalThis);