import {makeBed} from '../../experimental/anatomy/dt06-coupled.mjs';
const P=globalThis.PulmoDTPhysiology,A=globalThis.PulmoDTAnatomy;
const rows=[];
for(const seed of [2317,2346,2375]){
 const pressureBed=makeBed(seed,8,1),a=A.build({...A.defaults(),seed});
 const series=[.004,.002,.001,.0005].map(step_s=>P.simulate(P.defaults(),a,{step_s,pressureBed}));
 const metrics={};
 for(const k of Object.keys(series[0].cycle_drift)){
  const values=series.map(x=>x.summary[k]);
  const diff=v=>v.slice(1).map((x,i)=>x-v[i]);
  const extrapolated=diff(values).map((x,i)=>values[i+1]+x);
  metrics[k]={values,changes:diff(values),extrapolated,extrapolated_changes:diff(extrapolated)};
 }
 rows.push({seed,steps:series.map(x=>x.time_step_s),audits:series.map(x=>x.audit),metrics});
}
console.log(JSON.stringify(rows,null,2));
