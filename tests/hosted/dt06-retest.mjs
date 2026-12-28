// Run in a dedicated Node process. Never export candidate packets as DT05 artifacts.
import {makeBed} from '../../experimental/anatomy/dt06-coupled.mjs';
const P=globalThis.PulmoDTPhysiology,A=globalThis.PulmoDTAnatomy;
const original=P.simulate,cache=new Map();
function bed(seed,grid,spacing=1){
 const key=[seed,grid,spacing].join('/');
 if(!cache.has(key))cache.set(key,makeBed(seed,grid,spacing));
 return cache.get(key);
}
let coupled=true;
P.simulate=(p,a,o={})=>{
 if(!coupled)return original(p,a,o);
 const grid=o.structuralScenario?4:8,seed=a.parameters.seed;
 const physical=a.parameters.grid===grid?a:A.build({...a.parameters,grid});
 return original(p,physical,{...o,pressureBed:bed(seed,grid)});
};
for(const name of ['calibration','longitudinal','validation'])await import('../../experimental/anatomy/hosted-dt-'+name+'.js');
const V=globalThis.PulmoDTValidation,q=await V.lock(V.makePlan());
const f=await V.forecast(q);
console.error(f.baselines.map(x=>[x.status,x.reason]),f.failures);
async function score(){
 const r=await V.generateReference(q,f),z=await V.compare(q,f,r);
 return {status:z.evaluation_status,stress:z.structural_status,endpoints:z.endpoints,structural:z.structural_endpoints,numerics:z.numerical_diagnostics};
}
const matched=await score();
coupled=false;
const legacyComparator=await score();
P.simulate=original;
const refinement=[];
for(const spacing of [2,1])for(const step_s of [.004,.002]){
 const r=original(P.defaults(),A.build(),{step_s,pressureBed:bed(2317,8,spacing)});
 refinement.push({spacing,step_s,summary:r.summary,audit:r.audit});
}
console.log(JSON.stringify({candidate:'DT06.4',clinical_validated:false,protocol:q.protocol_sha256,rules:V.defaultRules(),rows:f.rows,matched,legacyComparator,refinement},null,2));
