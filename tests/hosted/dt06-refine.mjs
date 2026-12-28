import {makeBed} from '../../experimental/anatomy/dt06-coupled.mjs';
const P=globalThis.PulmoDTPhysiology,A=globalThis.PulmoDTAnatomy;
const rows=[];
for(const spacing of [2,1,.5]){
 const pressureBed=makeBed(2317,8,spacing);
 for(const step_s of [.004,.002,.001]){
  const r=P.simulate(P.defaults(),A.build(),{step_s,pressureBed});
  rows.push({step_s,spacing,summary:r.summary,audit:r.audit});
 }
}
console.log(JSON.stringify(rows,null,2));
