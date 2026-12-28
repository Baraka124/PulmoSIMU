// Isolated Node process. The protocol hash identifies the design only.
import {candidate} from '../../experimental/anatomy/dt06-corrected.mjs';
const P=globalThis.PulmoDTPhysiology,original=P.simulate,predict=candidate();
let raw=false;
P.simulate=(p,a,o)=>predict(p,a,{...o,raw});
for(const name of ['calibration','longitudinal','validation'])await import('../../experimental/anatomy/hosted-dt-'+name+'.js');
const V=globalThis.PulmoDTValidation,q=await V.lock(V.makePlan());
const f=await V.forecast(q);
console.error(f.baselines.map(x=>[x.status,x.reason]),f.failures);
async function score(){
 const r=await V.generateReference(q,f),z=await V.compare(q,f,r);
 return {status:z.evaluation_status,stress:z.structural_status,endpoints:z.endpoints,structural:z.structural_endpoints,numerics:z.numerical_diagnostics,diagnostics:r.diagnostics,reference:r.rows};
}
const corrected=await score();
raw=true;
const unscaled=await score();
P.simulate=original;
console.log(JSON.stringify({candidate:'DT06.7',clinical_validated:false,protocol:q.protocol_sha256,rules:V.defaultRules(),rows:f.rows,corrected,unscaled},null,2));
