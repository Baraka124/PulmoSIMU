/* Reference-centreline motion with sampled swept-envelope clearance.
 * No solved wall contact, force, deformable airway or calibrated shaft.
 */
(function(root){"use strict";
const clamp=(v,a,b)=>Math.max(a,Math.min(b,v));
function table(curve,mm){if(!curve||!Number.isFinite(mm)||mm<=0)throw Error("INVALID_METRIC");const a=curve.getLengths(128);if(!Array.isArray(a)||a.length<2||!a.every((v,i)=>Number.isFinite(v)&&v>=0&&(!i||v>=a[i-1]))||a[a.length-1]<=0)throw Error("INVALID_CURVE");return a.map(x=>x*mm);}
function arc(a,t){const u=clamp(t,0,1)*(a.length-1),i=Math.floor(u),j=Math.min(i+1,a.length-1);return a[i]+(a[j]-a[i])*(u-i);}
function parameter(a,s){s=clamp(s,0,a[a.length-1]);if(s===0)return 0;if(s===a[a.length-1])return 1;let lo=0,hi=a.length-1;while(hi-lo>1){const m=(hi+lo)>>1;if(a[m]<=s)lo=m;else hi=m;}return (lo+(s-a[lo])/Math.max(1e-12,a[hi]-a[lo]))/(a.length-1);}
function advance({curve,t,deltaMm,mmPerUnit,radiusMm,field,clearance,maxStepMm=.4,requireCertificate=false}){
 const a=table(curve,mmPerUnit),start=arc(a,t),end=Math.min(a.at(-1),start+clamp(deltaMm,0,30));
 if(![t,deltaMm,radiusMm,maxStepMm].every(Number.isFinite)||radiusMm<=0||maxStepMm<=0||maxStepMm>1||typeof field!=="function"||typeof clearance!=="function")throw Error("INVALID_SWEEP");
 if(requireCertificate&&!root.PulmoXRReferenceEnvelope)throw Error('REFERENCE_CERTIFICATE_UNAVAILABLE');
 let last=start,minMargin=Infinity,reason=null,previous=curve.getPoint(t);
 // A failed coarse step is not evidence that all shorter steps fail.
 const minStep=.0125;let attempts=0,step=maxStepMm;
 while(last<end-1e-9){
  if(++attempts>256){reason="REFERENCE_STEP_BUDGET";break;}
  const target=Math.min(end,last+step),p=parameter(a,target),v=curve.getPoint(p),distance=field([v.x,v.y,v.z])*mmPerUnit,margin=-distance-radiusMm;
  let failure=null;
  if(!Number.isFinite(margin)||!clearance(p))failure="NOMINAL_DIAMETER_LIMIT";
  else if(margin<.10)failure="REFERENCE_ENVELOPE_LIMIT";
  else if(root.PulmoXRReferenceEnvelope){
   const certificate=root.PulmoXRReferenceEnvelope.certify({points:[[previous.x,previous.y,previous.z],[v.x,v.y,v.z]].map(q=>q.map(x=>x*mmPerUnit)),field:q=>field(q.map(x=>x/mmPerUnit))*mmPerUnit,radiusMm,guardMm:.05,maxSamples:64});
   if(certificate.state!=="CERTIFIED_REFERENCE_CAPSULE")failure="REFERENCE_SWEEP_UNCERTIFIED";
  }
  if(failure){if(target-last>minStep){step=(target-last)/2;continue;}reason=failure;break;}
  previous=v;minMargin=Math.min(minMargin,margin);last=target;step=Math.min(maxStepMm,step*2);
 }
 return {t:parameter(a,last),movedMm:last-start,atEnd:last>=a.at(-1)-1e-8,blocked:!!reason,reason,minMarginMm:Number.isFinite(minMargin)?minMargin:null};
}
function withdraw({curve,t,deltaMm,mmPerUnit}){const a=table(curve,mmPerUnit),s=arc(a,t),d=clamp(deltaMm,0,30),used=Math.min(s,d);return {t:parameter(a,s-used),remainingMm:d-used,movedMm:used};}
function blend(distanceMm,lengthMm){const u=clamp(distanceMm/Math.max(lengthMm,.01),0,1);return 1-u*u*(3-2*u);}
root.PulmoXRReferenceMotion={table,arc,parameter,advance,withdraw,blend};if(typeof module!=="undefined")module.exports=root.PulmoXRReferenceMotion;
})(globalThis);