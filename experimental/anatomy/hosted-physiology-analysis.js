/* PHY02–03. Native measured-flow analysis and conservative solver input.
 * No inferred pressure, anatomy association, or parameter fit. */
(function(root){"use strict";
const check=(v,m)=>{if(!v)throw Error(m);};
const finite=x=>typeof x==="number"&&Number.isFinite(x);
const average=a=>a.length?a.reduce((s,x)=>s+x,0)/a.length:null;
function source(r){
 check(r?.schema==="pulmo.measured-cpap/1"&&Array.isArray(r.values?.time)&&Array.isArray(r.values?.flow),"Processed physiological recording required");
 const t=r.values.time,q=r.values.flow;
 check(t.length===q.length&&t.length>=3&&t.length<=200000&&t.every((v,i)=>finite(v)&&(!i||v>t[i-1]))&&q.every(v=>v===null||finite(v))&&finite(r.medianIntervalS)&&r.medianIntervalS>0,"Invalid measured flow grid");
 return {t,q};
}
// Integrate positive and negative parts of each piecewise-linear native sample interval.
function areas(a,b,dt){
 if(a>=0&&b>=0)return [dt*(a+b)/2,0];
 if(a<=0&&b<=0)return [0,-dt*(a+b)/2];
 const fraction=Math.abs(a)/(Math.abs(a)+Math.abs(b));
 return a>0?[a*dt*fraction/2,-b*dt*(1-fraction)/2]:[b*dt*(1-fraction)/2,-a*dt*fraction/2];
}
function analyze(record,{thresholdLS=.02,minPhaseS=.2,maxGapFactor=1.5}={}){
 const {t,q}=source(record);
 check(finite(thresholdLS)&&thresholdLS>0&&thresholdLS<=1&&finite(minPhaseS)&&minPhaseS>=.03&&minPhaseS<=5&&finite(maxGapFactor)&&maxGapFactor>=1&&maxGapFactor<=3,"Invalid explicit segmentation settings");
 const gap=record.medianIntervalS*maxGapFactor,segments=[];
 let first=-1;
 for(let i=0;i<q.length;i++){
  if(q[i]===null){if(first>=0)segments.push([first,i-1]);first=-1;continue;}
  if(first<0)first=i;
  else if(t[i]-t[i-1]>gap){segments.push([first,i-1]);first=i;}
 }
 if(first>=0)segments.push([first,q.length-1]);
 const cycles=[];let coveredS=0,allIn=0,allOut=0;
 const classify=v=>v>=thresholdLS?1:v<=-thresholdLS?-1:0;
 for(const [a,b] of segments){
  if(b<=a)continue;coveredS+=t[b]-t[a];
  const phases=[];let i=a;
  while(i<=b){const sign=classify(q[i]),start=i;while(i<b&&classify(q[i+1])===sign)i++;const end=i++;
   if(sign&&t[end]-t[start]+1e-10>=minPhaseS&&phases.at(-1)?.sign!==sign)phases.push({sign,start});
  }
  for(let k=a+1;k<=b;k++){const [vin,vout]=areas(q[k-1],q[k],t[k]-t[k-1]);allIn+=vin;allOut+=vout;}
  for(let k=0;k+2<phases.length;k++){
   const [p,e,n]=phases.slice(k,k+3);if(p.sign!==1||e.sign!==-1||n.sign!==1)continue;
   let vin=0,vout=0,peakIn=-Infinity,peakOut=Infinity;
   for(let j=p.start;j<n.start;j++){peakIn=Math.max(peakIn,q[j]);peakOut=Math.min(peakOut,q[j]);const x=areas(q[j],q[j+1],t[j+1]-t[j]);vin+=x[0];vout+=x[1];}
   const duration=t[n.start]-t[p.start];
   cycles.push({startIndex:p.start,expirationThresholdIndex:e.start,endIndex:n.start,startS:t[p.start],endS:t[n.start],cycleDurationS:duration,positiveToNegativeThresholdS:t[e.start]-t[p.start],negativeToNextPositiveThresholdS:t[n.start]-t[e.start],inspiredL:vin,expiredL:vout,netL:vin-vout,peakInspiratoryLS:peakIn,peakExpiratoryLS:peakOut});
  }
 }
 const cycleTime=cycles.reduce((s,c)=>s+c.cycleDurationS,0),inspired=cycles.reduce((s,c)=>s+c.inspiredL,0);
 return {schema:"pulmo.measured-breath-analysis/1",method:"SUSTAINED_SIGN_THRESHOLD_POSITIVE_INSPIRATION",settings:{thresholdLS,minPhaseS,maxGapFactor},completeCycles:cycles.length,cycles,continuousSegments:segments.length,observedDurationS:coveredS,excludedDurationS:Math.max(0,record.durationS-coveredS),observedInspiredL:allIn,observedExpiredL:allOut,meanInspiredL:average(cycles.map(c=>c.inspiredL)),meanExpiredL:average(cycles.map(c=>c.expiredL)),cycleRatePerMin:cycleTime?60*cycles.length/cycleTime:null,inspiredVolumeRateLMin:cycleTime?60*inspired/cycleTime:null,clinicalValidated:false,limitations:["Threshold-defined cycle candidates, not independently validated breath annotations","Partial edge cycles and gap-crossing cycles excluded","Phase threshold intervals include intervening pauses","Native source flow integrated without baseline correction; leaks or processing may affect volume","Recorded volume and source inspiration indices unchanged"]};
}
function prepare(record,{startIndex,endIndex,maxSamples=201,sourceSha256}={}){
 const {t,q}=source(record);check(/^[a-f0-9]{64}$/.test(sourceSha256||""),"Original file digest required");
 check(Number.isSafeInteger(startIndex)&&Number.isSafeInteger(endIndex)&&startIndex>=0&&endIndex<t.length&&endIndex>startIndex&&Number.isSafeInteger(maxSamples)&&maxSamples>=3&&maxSamples<=201,"Select valid continuous window and grid budget");
 const duration=t[endIndex]-t[startIndex];check(duration<=300&&duration>=1e-5,"Solver duration out of range");
 for(let i=startIndex;i<=endIndex;i++)check(finite(q[i])&&Math.abs(q[i])<=1000&&(! (i>startIndex)||t[i]-t[i-1]<=1.5*record.medianIntervalS),"Window contains invalid flow or time gap");
 const stride=Math.ceil((endIndex-startIndex)/(maxSamples-1)),times=[0],flow=[q[startIndex]*.001];let native=0,model=0;
 for(let left=startIndex;left<endIndex;){
  const right=Math.min(endIndex,left+stride);let integral=0;
  for(let i=left+1;i<=right;i++)integral+=(q[i]+q[i-1])*.5*(t[i]-t[i-1])*.001;
  const dt=t[right]-t[left];check(dt>=1e-5,"Solver grid interval too small");
  times.push(t[right]-t[startIndex]);flow.push(integral/dt);native+=integral;model+=flow.at(-1)*dt;left=right;
 }
 return {schema:"pulmo.measured-flow-boundary/1",sourceSha256,sourceIndices:[startIndex,endIndex],sourceTimeS:[t[startIndex],t[endIndex]],method:"NATIVE_TRAPEZOID_INTEGRAL_TO_BACKWARD_EULER_INTERVAL_MEAN",times_s:times,flow_m3_s:flow,sourceNetVolumeM3:native,solverNetVolumeM3:model,volumeResidualM3:model-native,pressureUsed:false,anatomyLinked:false,clinicalValidated:false};
}
function draft(boundary,nodeId){
 check(boundary?.schema==="pulmo.measured-flow-boundary/1"&&Number.isSafeInteger(nodeId)&&nodeId>=0,"Explicit candidate injection node ID required");
 // Exact existing transient_flow_workflow parameter keys; incomplete physical
 // parameters deliberately remain empty and operator attestation remains false.
 return {times_s:boundary.times_s.slice(),pressure_waveforms_Pa:{},compliances_m3_Pa:{},initial_pressures_Pa:{},quadratic_losses_Pa_s2_m6:{},injection_waveforms_m3_s:{[String(nodeId)]:boundary.flow_m3_s.slice()},operator_parameters_attested:false};
}
const api=Object.freeze({analyze,prepare,draft});root.PulmoMeasuredAnalysis=api;if(typeof module!=="undefined")module.exports=api;
})(globalThis);
