import {candidate} from '../../experimental/anatomy/dt06-corrected.mjs';
const predict=candidate(),A=PulmoDTAnatomy,p=PulmoDTPhysiology.defaults(),rows=[];
for(const seed of [2317,2346,2375]){
 const a=A.build({...A.defaults(),seed,grid:4});
 for(const referenceMultiplier of [.9,1,1.1]){
  const r=predict(p,a,{structuralScenario:true,referenceMultiplier});
  rows.push({seed,referenceMultiplier,scale:r.scale,pressure_mmHg:r.summary.mean_PA_mmHg,output_L_min:r.summary.mean_cardiac_output_L_min});
 }
}
console.log(JSON.stringify(rows,null,2));
