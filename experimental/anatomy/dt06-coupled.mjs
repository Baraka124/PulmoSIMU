import {pressureClosure} from './dt06-pressure.mjs';
import './hosted-dt-physiology.js';
const A=globalThis.PulmoDTAnatomy,P=globalThis.PulmoDTPhysiology;
// Fixed 9 mmHg head for tabulation only. Invert monotone volume curves
// so existing conservative inflow and outflow update capillary storage.
export function makeBed(seed,grid,spacing=2){
 if(![.5,1,2].includes(spacing))throw Error('Invalid spacing');
 const solve=pressureClosure({seed,grid}),tables=A.L.map(()=>[]);
 for(let p=-3.5;p<=34.5;p+=spacing){
  solve(p+4.5,p-4.5,0).lobes.forEach((l,j)=>{
   const t=tables[j];
   if(t.length&&l.capillary_ml<=t.at(-1).volume)throw Error('Nonmonotone storage');
   t.push({volume:l.capillary_ml,pressure:p,response:l.response,recruitment:l.recruitment});
  });
 }
 function state(j,V){
  const t=tables[j];
  if(!(V>=t[0].volume&&V<=t.at(-1).volume))throw Error('Outside storage table '+V);
  let i=1;
  while(t[i].volume<V)i++;
  const a=t[i-1],b=t[i],f=(V-a.volume)/(b.volume-a.volume);
  const mix=k=>a[k]+f*(b[k]-a[k]);
  return {pressure:mix('pressure'),response:mix('response'),recruitment:mix('recruitment')};
 }
 return Object.freeze({seed,grid,state});
}
export function ensemble(seed=2317,p=P.defaults(),step_s=.004,spacing=2){
 const run=(grid,raw,bed)=>{
  const a=A.build({...A.defaults(),seed,grid});
  const r=P.simulate(p,a,{step_s,structuralScenario:raw,pressureBed:bed});
  if(!(r.audit.max_blood_volume_residual_ml<1e-6&&Math.max(...r.audit.max_species_residual_ml)<1e-6))throw Error('Conservation failure');
  return {grid,raw,summary:r.summary,audit:r.audit,drift:r.cycle_drift};
 };
 const four=makeBed(seed,4,spacing),eight=makeBed(seed,8,spacing);
 const runs=[run(8,false,eight),run(4,false,four),run(4,true,four)];
 const keys=Object.keys(runs[0].drift);
 const delta=i=>Object.fromEntries(keys.map(k=>[k,runs[i].summary[k]-runs[0].summary[k]]));
 return {seed,step_s,spacing,parameters:p,runs,anchored_delta:delta(1),raw_delta:delta(2),clinical_validated:false};
}
