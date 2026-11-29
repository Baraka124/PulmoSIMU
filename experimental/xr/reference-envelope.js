/* Conservative clearance certificates for the authored swept-ball union.
 * field is the minimum distance-to-a-selected-ball function in mm.
 * A negative value witnesses an inscribed ball, NOT a general signed distance.
 * Certified chords plus radius are contained in the modeled union; neither
 * patient anatomy nor the triangulated visual wall is certified.
 */
(function(root){"use strict";
const finite=Number.isFinite,valid=p=>Array.isArray(p)&&p.length===3&&p.every(finite);
const dist=(a,b)=>Math.hypot(...a.map((v,i)=>v-b[i]));
function certify({points,field,radiusMm,guardMm=.05,maxSamples=8192,minIntervalMm=.025}={}){
 const absent=(reason,samples=0)=>({state:"UNRESOLVED",reason,samples,minWitnessMarginMm:null,certifiedMarginMm:null,forceN:null,clinicalValidated:false});
 if(!Array.isArray(points)||!points.length||points.length>4096||!points.every(valid)||typeof field!=="function"||!finite(radiusMm)||radiusMm<=0||!finite(guardMm)||guardMm<0||!Number.isInteger(maxSamples)||maxSamples<1||maxSamples>20000||!finite(minIntervalMm)||minIntervalMm<=0)return absent("INVALID_INPUT");
 let samples=0,witness=Infinity,certified=Infinity;
 function sample(p){if(++samples>maxSamples)throw Error("SAMPLE_BUDGET");const v=field(p);if(!finite(v))throw Error("INVALID_FIELD");const m=-v-radiusMm;witness=Math.min(witness,m);return m;}
 function span(a,b,depth){
  const mid=a.map((v,i)=>(v+b[i])/2),len=dist(a,b),m=sample(mid),lower=m-len/2;
  if(lower>=guardMm){certified=Math.min(certified,lower);return true;}
  // A nonpositive witness does NOT prove the capsule intersects the union's
  // exterior; different balls can overlap. Withhold certification instead.
  if(len<=minIntervalMm||depth>=20||m<0)return false;
  return span(a,mid,depth+1)&&span(mid,b,depth+1);
 }
 try{
  if(points.length===1){const m=sample(points[0]);if(m<guardMm)return absent("INSUFFICIENT_WITNESS",samples);certified=m;}
  else for(let i=1;i<points.length;i++)if(!span(points[i-1],points[i],0))return {...absent("INSUFFICIENT_WITNESS",samples),minWitnessMarginMm:witness};
  return {state:"CERTIFIED_REFERENCE_CAPSULE",reason:null,samples,minWitnessMarginMm:witness,certifiedMarginMm:certified,forceN:null,clinicalValidated:false};
 }catch(e){return absent(e.message,samples);}
}
root.PulmoXRReferenceEnvelope={certify};if(typeof module!=="undefined")module.exports=root.PulmoXRReferenceEnvelope;
})(globalThis);