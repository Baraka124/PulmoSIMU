/* PHY04: local display-trace comparison, not full Python package verification. */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);};
const finite=v=>typeof v==="number"&&Number.isFinite(v),hash=v=>typeof v==="string"&&/^[a-f0-9]{64}$/.test(v);
function trace(doc){
 check(doc?.schema==="pulmo.transient-trace/1"&&Array.isArray(doc.times_s)&&doc.times_s.length>=2&&doc.times_s.length<=402&&doc.times_s[0]===0&&doc.times_s.every((v,i)=>finite(v)&&(!i||v>doc.times_s[i-1]))&&doc.times_s.at(-1)<=300,"Expected exported transient airway display trace");
 check(Array.isArray(doc.edges)&&doc.edges.length>0&&doc.edges.length<=8&&doc.edges.every(e=>Number.isSafeInteger(e.id)&&e.id>=0&&Array.isArray(e.flow_m3_s)&&e.flow_m3_s.length===doc.times_s.length&&e.flow_m3_s.every(v=>finite(v)&&Math.abs(v)<=1))&&new Set(doc.edges.map(e=>e.id)).size===doc.edges.length,"Invalid or duplicate model flow channel");
 return {times:doc.times_s.slice(),edges:doc.edges.map(e=>({id:e.id,values:e.flow_m3_s.slice()})),stride:Number.isSafeInteger(doc.sample_stride)&&doc.sample_stride>=1?doc.sample_stride:null};
}
function compare(record,model,{edgeId,sourceStartS,flowSign,maxGapS,sourceSha256,modelSha256,attested=false}={}){
 check(attested===true&&hash(sourceSha256)&&hash(modelSha256),"Explicit reviewed mapping and file digests required");
 check(record?.schema==="pulmo.measured-cpap/1"&&finite(sourceStartS)&&[1,-1].includes(flowSign)&&finite(maxGapS)&&maxGapS>0&&maxGapS<=300,"Explicit alignment, direction and gap bound required");
 const t=record.values.time,q=record.values.flow;
 check(Array.isArray(t)&&Array.isArray(q)&&t.length===q.length&&t.length>=3&&t.length<=200000&&t.every((v,i)=>finite(v)&&(!i||v>t[i-1]))&&q.every(v=>v===null||finite(v))&&sourceStartS>=t[0]&&sourceStartS<t.at(-1),"Invalid recording or source start");
 const m=trace(model),edge=m.edges.find(e=>e.id===edgeId);check(edge,"Choose a model edge");
 let j=0,sum=0,sq=0,abs=0,max=0,outside=0,missing=0,gap=0;const rows=[];
 for(let i=0;i<t.length;i++){
  const x=t[i]-sourceStartS;if(x<0||x>m.times.at(-1)){outside++;continue;}if(q[i]===null){missing++;continue;}
  while(j+1<m.times.length&&m.times[j+1]<x)j++;
  let prediction;
  if(x===m.times[j])prediction=edge.values[j];
  else if(x===m.times[j+1])prediction=edge.values[j+1];
  else{const dt=m.times[j+1]-m.times[j];if(dt>maxGapS){gap++;continue;}prediction=edge.values[j]+(edge.values[j+1]-edge.values[j])*(x-m.times[j])/dt;}
  const observed=q[i]*.001*flowSign,error=prediction-observed;
  check(finite(error),"Nonfinite comparison");sum+=error;sq+=error*error;abs+=Math.abs(error);max=Math.max(max,Math.abs(error));
  rows.push({sourceIndex:i,timeS:x,observedM3S:observed,predictedM3S:prediction,residualM3S:error});
 }
 check(rows.length>=3,"Fewer than three overlapping eligible samples");
 return {schema:"pulmo.local-flow-comparison/1",sourceSha256,modelSha256,edgeId,sourceStartS,flowSign,maxGapS,displayStride:m.stride,metrics:{samples:rows.length,outside,missing,gap,biasM3S:sum/rows.length,rmseM3S:Math.sqrt(sq/rows.length),maeM3S:abs/rows.length,maxAbsM3S:max},rows,sourceCalibrationVerified:false,modelPublicationVerified:false,solverReplayed:false,independentValidation:false,clinicalValidated:false,limitations:["Display trace only; not full NPZ result or verified publication","Operator-declared time origin and edge direction, no fitted clock calibration","No extrapolation or interpolation across gaps above explicit limit","Same input/output or unrelated subject comparison is not independent validation","Venturi pressure is not compared to model pressure"]};
}
root.PulmoMeasuredComparison=Object.freeze({trace,compare});
})(globalThis);
