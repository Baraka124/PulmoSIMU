/* Evidence boundary for rigid-reference instrument geometry.
 * No material coefficients inferred from appearance; no force or injury prediction.
 */
(function(root){"use strict";
const finite=Number.isFinite,valid=p=>Array.isArray(p)&&p.length===3&&p.every(finite);
const sub=(a,b)=>a.map((v,i)=>v-b[i]),norm=a=>Math.hypot(...a);
const absent=()=>({state:"UNAVAILABLE",minMarginMm:null,maxCurvaturePerMm:null,lengthMm:null,samples:0,forceN:null,torqueNm:null,injury:null,physiologyValidated:false});
function audit({points,field,radiusMm,stepMm=.4}={}){
 if(!Array.isArray(points)||points.length<2||points.length>4096||!points.every(valid)||typeof field!=="function"||!finite(radiusMm)||radiusMm<=0||!finite(stepMm)||stepMm<=0||stepMm>1)return absent();
 let margin=Infinity,kappa=0,length=0,samples=0;
 for(let i=1;i<points.length;i++){
  const a=points[i-1],b=points[i],d=sub(b,a),len=norm(d);if(len<1e-8)continue;
  length+=len;const n=Math.max(1,Math.ceil(len/stepMm));if(samples+n+1>10000)return absent();
  for(let j=0;j<=n;j++){const v=field(a.map((x,k)=>x+d[k]*j/n));if(!finite(v))return absent();margin=Math.min(margin,-v-radiusMm);samples++;}
  if(i>1){const prev=sub(a,points[i-2]),l=norm(prev);if(l>1e-8){const cos=prev.reduce((s,v,k)=>s+v*d[k],0)/(l*len);kappa=Math.max(kappa,Math.acos(Math.max(-1,Math.min(1,cos)))/((l+len)/2));}}
 }
 if(!samples||!finite(margin))return absent();
 return {...absent(),state:margin<0?"GEOMETRIC_INTERFERENCE":"NO_SAMPLED_INTERFERENCE",minMarginMm:margin,maxCurvaturePerMm:kappa,lengthMm:length,samples,model:"SAMPLED_RIGID_REFERENCE_ENVELOPE",materialCharacterized:false};
}
function readout(e){if(!e||!finite(e.minMarginMm))return "Unavailable";return e.minMarginMm.toFixed(2)+" mm";}
function capabilities(){return {patientMotion:"UNAVAILABLE",force:"UNAVAILABLE",injury:"UNAVAILABLE",vascularRisk:"UNAVAILABLE",ecg:"UNAVAILABLE",respiration:"UNAVAILABLE",geometry:"SYNTHETIC_REFERENCE",clinicalValidated:false};}
root.PulmoXRFidelity={audit,readout,capabilities};if(typeof module!=="undefined")module.exports=root.PulmoXRFidelity;
})(globalThis);