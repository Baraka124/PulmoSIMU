import {makeBed} from './dt06-coupled.mjs';
const A=globalThis.PulmoDTAnatomy,simulate=globalThis.PulmoDTPhysiology.simulate;
export function candidate(){
 const beds=new Map();
 return function predict(p,a,{step_s=.004,structuralScenario=false,raw=false,referenceMultiplier=1,regional=null}={}){
  const grid=structuralScenario?4:8,seed=a.parameters.seed,key=seed+'/'+grid;
  if(!beds.has(key))beds.set(key,makeBed(seed,grid,1));
  const bed=beds.get(key);
  const geom=a.parameters.grid===grid?a:A.build({...a.parameters,grid});
  const total=stress=>A.coefficients(geom,{structuralScenario:stress}).reduce((s,l)=>s+l.hydraulic_conductance_factor,0);
  // One common reference for the whole lung. Retain regional shares.
  if(!Number.isFinite(referenceMultiplier)||referenceMultiplier<=0)throw Error("Invalid reference multiplier");
  const scale=structuralScenario&&!raw?referenceMultiplier*total(false)/total(true):1;
  const pressureBed={seed,grid,state(j,v){
   const s=bed.state(j,v);
   s.response*=scale;
   return s;
  }};
  function run(h){
   const r=simulate(p,geom,{step_s:h,pressureBed,regional,structuralScenario});
   if(!(r.audit.max_blood_volume_residual_ml<1e-6&&Math.max(...r.audit.max_species_residual_ml)<1e-6))throw Error('Conservation failure');
   return r;
  }
  const coarse=run(step_s),fine=run(step_s/2);
  function extrapolate(x,y){
   if(Array.isArray(x))return x.map((v,i)=>extrapolate(v,y[i]));
   const z=2*y-x;
   if(!Number.isFinite(z))throw Error('Invalid extrapolation');
   return z;
  }
  const summary=Object.fromEntries(Object.keys(fine.summary).map(k=>[k,extrapolate(coarse.summary[k],fine.summary[k])]));
  return {summary,scale,parameters:p,anatomy_parameters:geom.parameters,geometry_basis:raw?'RAW':'SHARED_TOTAL',time_step_s:fine.time_step_s,simulated_duration_s:fine.simulated_duration_s,audit:fine.audit,coarseAudit:coarse.audit,cycle_drift:fine.cycle_drift,clinical_validated:false};
 };
}
