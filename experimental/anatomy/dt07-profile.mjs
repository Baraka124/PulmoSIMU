import {candidate} from './dt06-corrected.mjs';
const A=globalThis.PulmoDTAnatomy,P=globalThis.PulmoDTPhysiology;
const schema='pulmo.synthetic-profile/1';
function check(ok,msg){if(!ok)throw Error(msg)}
function fields(x,keys){
 check(x&&Object.getPrototypeOf(x)===Object.prototype&&Object.keys(x).length===keys.length&&keys.every(k=>Object.hasOwn(x,k)),'Invalid profile fields');
}
function number(x,unit){
 fields(x,['value','unit']);
 check(x.unit===unit&&Number.isFinite(x.value)&&x.value>0,'Expected positive '+unit);
 return x.value;
}
const quantity=(value,unit)=>({value,unit});
export function example(){
 return {schema,origin:'SYNTHETIC',seed:2317,heart:quantity(75,'bpm'),respiration:quantity(15,'breaths/min'),
 oxygen:quantity(21,'%'),hemoglobin:quantity(150,'g/L'),
 lobes:A.L.map((lobe,i)=>({lobe,rest:quantity(Math.round(3500*A.W[i]),'mL'),airway:quantity(1,'ratio'),vascular:quantity(1,'ratio')})),
 observations:[]};
}
const units={mean_PA_mmHg:'mmHg',mean_PaO2_mmHg:'mmHg',mean_PaCO2_mmHg:'mmHg',tidal_volume_L:'L',mean_cardiac_output_L_min:'L/min'};
export function mapProfile(x){
 fields(x,Object.keys(example()));
 check(x.schema===schema&&x.origin==='SYNTHETIC','Synthetic profiles only');
 const geometry=A.validate({...A.defaults(),seed:x.seed});
 const physiology=P.parameters({...P.defaults(),heart_rate_bpm:number(x.heart,'bpm'),period_s:60/number(x.respiration,'breaths/min'),
 inspired_O2:number(x.oxygen,'%')/100,Hb_g_dL:number(x.hemoglobin,'g/L')/10});
 check(Array.isArray(x.lobes)&&x.lobes.length===5,'Five lobes required');
 const regional={volume_L:[],airway:[],vascular:[]};
 for(const id of A.L){
  const row=x.lobes.find(r=>r?.lobe===id);
  fields(row,['lobe','rest','airway','vascular']);
  const v=number(row.rest,'mL')/1000,a=number(row.airway,'ratio'),b=number(row.vascular,'ratio');
  check(v>=.1&&v<=3&&a>=1&&a<=6&&b>=1&&b<=5,'Outside research bounds');
  regional.volume_L.push(v);regional.airway.push(a);regional.vascular.push(b);
 }
 check(Array.isArray(x.observations)&&x.observations.length<=5,'Invalid observations');
 const seen=new Set(),observations=[];
 for(const o of x.observations){
  fields(o,['key','measurement','sd','role']);
  check(typeof o.key==='string'&&Object.hasOwn(units,o.key)&&!seen.has(o.key)&&['training','holdout'].includes(o.role),'Invalid endpoint or role');
  seen.add(o.key);
  const unit=units[o.key];
  observations.push({key:o.key,unit,value:number(o.measurement,unit),sigma:number(o.sd,unit),role:o.role});
 }
 return {schema,origin:x.origin,clinical_validated:false,lobe_order:[...A.L],geometry,physiology,regional,observations,
 assumptions:['Generated vascular topology','Fixed lobar compliance weights and capillary reference volumes','Assumed resistance ratios','Absolute conductance uncertain']};
}
export function profileRunner(){
 const predict=candidate();
 return input=>{
  const mapping=mapProfile(input);
  const r=predict(mapping.physiology,A.build(mapping.geometry),{regional:mapping.regional});
  const lobes=A.L.map((lobe,i)=>({lobe,inspired_L_min:r.summary.regional_inspired_L_min[i],perfusion_L_min:r.summary.regional_perfusion_L_min[i]}));
  return {mapping,lobes,summary:r.summary,audit:r.audit,coarseAudit:r.coarseAudit,clinical_validated:false};
 };
}
