/* Manufactured deterministic R6-shaped fixture. Deliberately unequal lobes and
 * exact zero-perfusion / zero-ventilation cases. No clinical data. */
const L=["LUL","LLL","RUL","RML","RLL"];
function fixture(){
 const times=Array.from({length:41},(_,i)=>i/10),p={operator_parameters_attested:true,parameter_source:"ASSUMED_RESEARCH",pulmonary_arterial_pressure_Pa:2000,pulmonary_venous_pressure_Pa:600,dry_gas_pressure_mmHg:713,fresh_gas_STPD_per_source_L:.83,inspired_O2_fraction:.21,hemoglobin_g_dL:15,venous_PO2_mmHg:40,venous_PCO2_mmHg:46,venous_CO2_content_ml_dL:52,CO2_slope_ml_dL_mmHg:.6,P50_mmHg:26.8,hill_exponent:2.7,lobes:Object.fromEntries(L.map((l,j)=>[l,{fresh_fraction:j===3||j===4?0:.7,reference_vascular_resistance_Pa_s_m3:8.4e7,volume_resistance_coefficient:0}]))};
 let vol=Array(5).fill(800);
 const frames=times.map((time_s,i)=>{
  const wave=Math.sin(2*Math.PI*time_s/4),flow_L_s=[.12,.10,.08,.07,0].map((v,j)=>v*wave),pressure_trachea_Pa=2100,effective_resistance_Pa_s_m3=[1e7,1e7,10000,1e7,10000],alveolar_pressure_Pa=flow_L_s.map((v,j)=>pressure_trachea_Pa-effective_resistance_Pa_s_m3[j]*v/1000);
  if(i)vol=vol.map((x,j)=>x+1000*flow_L_s[j]*(times[i]-times[i-1]));
  return {time_s,flow_L_s,volume_ml:vol.slice(),alveolar_pressure_Pa,pressure_trachea_Pa,pleural_pressure_Pa:Array(5).fill(-40*wave),total_flow_L_s:flow_L_s.reduce((s,v)=>s+v,0),effective_resistance_Pa_s_m3};
 });
 const cf=frames.map(f=>{const effective_downstream_pressure_Pa=f.alveolar_pressure_Pa.map(v=>Math.max(v,p.pulmonary_venous_pressure_Pa)),vascular_resistance_Pa_s_m3=L.map(l=>p.lobes[l].reference_vascular_resistance_Pa_s_m3),regional_perfusion_L_min=effective_downstream_pressure_Pa.map((v,j)=>60000*Math.max(0,p.pulmonary_arterial_pressure_Pa-v)/vascular_resistance_Pa_s_m3[j]);return {time_s:f.time_s,effective_downstream_pressure_Pa,vascular_resistance_Pa_s_m3,regional_perfusion_L_min,pulmonary_flow_L_min:regional_perfusion_L_min.reduce((s,v)=>s+v,0),pressure_balance_residual_Pa:Array(5).fill(0)};});
 const avg=a=>a.slice(1).reduce((s,v,i)=>s+v*(times[i+1]-times[i]),0)/times.at(-1),oc=x=>1.34*p.hemoglobin_g_dL/(1+(p.P50_mmHg/x)**p.hill_exponent)+.003*x,cv=oc(p.venous_PO2_mmHg);
 const rows=L.map((l,j)=>{const inspired_ventilation_L_min=60*avg(frames.map(f=>Math.max(0,f.flow_L_s[j]))),fresh_ventilation_source_L_min=inspired_ventilation_L_min*p.lobes[l].fresh_fraction,fresh_ventilation_STPD_L_min=fresh_ventilation_source_L_min*p.fresh_gas_STPD_per_source_L,mean_perfusion_L_min=avg(cf.map(f=>f.regional_perfusion_L_min[j])),v=fresh_ventilation_STPD_L_min,q=mean_perfusion_L_min,k=v*1000/p.dry_gas_pressure_mmHg,pi=p.inspired_O2_fraction*p.dry_gas_pressure_mmHg;
  let lo=p.venous_PO2_mmHg,hi=pi;for(let i=0;i<100;i++){const m=(lo+hi)/2;if(k*(pi-m)>10*q*(oc(m)-cv))lo=m;else hi=m;}
  const po=(lo+hi)/2,pc=Math.min(p.venous_PCO2_mmHg,10*q*p.CO2_slope_ml_dL_mmHg*p.venous_PCO2_mmHg/(k+10*q*p.CO2_slope_ml_dL_mmHg)),inactive=v===0&&q===0,co=oc(po),cc=p.venous_CO2_content_ml_dL+p.CO2_slope_ml_dL_mmHg*(pc-p.venous_PCO2_mmHg);
  return {inspired_ventilation_L_min,fresh_ventilation_source_L_min,fresh_ventilation_STPD_L_min,mean_perfusion_L_min,V_Q_source:q?fresh_ventilation_source_L_min/q:null,alveolar_PO2_mmHg:inactive?null:po,alveolar_PCO2_mmHg:inactive?null:pc,end_capillary_O2_ml_dL:inactive?null:co,end_capillary_CO2_ml_dL:inactive?null:cc,O2_uptake_ml_min:inactive?0:10*q*(co-cv),CO2_release_ml_min:inactive?0:10*q*(p.venous_CO2_content_ml_dL-cc),O2_balance_residual_ml_min:0,CO2_balance_residual_ml_min:0};
 });
 const total=k=>rows.reduce((s,x)=>s+x[k],0),q=total("mean_perfusion_L_min"),v=total("fresh_ventilation_source_L_min"),mix=k=>rows.filter(x=>x.mean_perfusion_L_min>0).reduce((s,x)=>s+x[k]*x.mean_perfusion_L_min,0)/q;
 const ct_sha256="a".repeat(64),b={schema:"pulmo.coupled-respiration-experiment/1",lobes:L,ct_sha256,last_cycle:{frames}},c={schema:"pulmo.cardiopulmonary-experiment/1",review:"PENDING",clinical_navigation_allowed:false,lobes:L,ct_sha256,parameters:p,results:{frames:cf,lobes:Object.fromEntries(L.map((l,j)=>[l,rows[j]])),totals:{mean_pulmonary_flow_L_min:q,fresh_ventilation_source_L_min:v,V_Q_source:v/q,O2_uptake_ml_min:total("O2_uptake_ml_min"),CO2_release_ml_min:total("CO2_release_ml_min"),mixed_arterial_O2_ml_dL:mix("end_capillary_O2_ml_dL"),mixed_arterial_CO2_ml_dL:mix("end_capillary_CO2_ml_dL"),O2_mixing_residual_ml_min:0,CO2_mixing_residual_ml_min:0}}};
 return {b,c};
}
module.exports={fixture};
