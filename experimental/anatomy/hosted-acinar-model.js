/* LL.19–20: two parallel representative acinar groups, finite effective gas transfer.
 * Assumed research only. Units: dry STPD L/min, blood L/min, mmHg, mL/dL.
 * No individual acinar geometry, diffusion-capacity measurement or clinical prediction.
 */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoAcinarModel=api;})(globalThis,function(){
"use strict";
const SCHEMA="pulmo.acinar-transfer/1";
const defaults=()=>({ventilation_STPD_L_min:4,perfusion_L_min:5,ventilation_share_A:.5,perfusion_share_A:.5,transfer_share_A:.5,O2_conductance_ml_min_mmHg:22,CO2_conductance_ml_min_mmHg:220,thickness_factor_A:1,thickness_factor_B:1,dry_gas_pressure_mmHg:713,inspired_O2_fraction:.21,hemoglobin_g_dL:15,venous_PO2_mmHg:40,venous_PCO2_mmHg:46,venous_CO2_content_ml_dL:52,CO2_slope_ml_dL_mmHg:.6,P50_mmHg:26.8,hill_exponent:2.7});
const bounds={ventilation_STPD_L_min:[0,120],perfusion_L_min:[0,50],ventilation_share_A:[0,1],perfusion_share_A:[0,1],transfer_share_A:[0,1],O2_conductance_ml_min_mmHg:[0,10000],CO2_conductance_ml_min_mmHg:[0,100000],thickness_factor_A:[.1,10],thickness_factor_B:[.1,10],dry_gas_pressure_mmHg:[100,1000],inspired_O2_fraction:[.1,1],hemoglobin_g_dL:[1,30],venous_PO2_mmHg:[1,100],venous_PCO2_mmHg:[1,150],venous_CO2_content_ml_dL:[1,100],CO2_slope_ml_dL_mmHg:[.001,2],P50_mmHg:[10,60],hill_exponent:[1,5]};
function validate(p){if(!p||Object.keys(p).length!==Object.keys(bounds).length)throw Error("Invalid parameter structure");for(const [k,[a,b]] of Object.entries(bounds))if(!Number.isFinite(p[k])||p[k]<a||p[k]>b)throw Error("Invalid "+k.replaceAll("_"," "));if(p.inspired_O2_fraction*p.dry_gas_pressure_mmHg<=p.venous_PO2_mmHg||p.venous_PCO2_mmHg>=p.dry_gas_pressure_mmHg||p.venous_CO2_content_ml_dL<p.CO2_slope_ml_dL_mmHg*p.venous_PCO2_mmHg)throw Error("Inspired / venous gas domain rejected");}
const oxygen=(x,p)=>1.34*p.hemoglobin_g_dL*(x>0?1/(1+(p.P50_mmHg/x)**p.hill_exponent):0)+.003*x;
function transfer(V,Q,D,E,p){
 const k=1000*V/p.dry_gas_pressure_mmHg,b=10*Q,pi=p.inspired_O2_fraction*p.dry_gas_pressure_mmHg,pv=p.venous_PO2_mmHg,pcv=p.venous_PCO2_mmHg,cv=oxygen(pv,p),ccv=p.venous_CO2_content_ml_dL,slope=p.CO2_slope_ml_dL_mmHg;
 let pa=V?pi:null,pb=Q?pv:null,ca=V?0:null,cb=Q?pcv:null,O=0,C=0;
 // Degenerate states: when an air-side or blood-side reservoir is absent, its
 // pressure is not reported unless a positive membrane conductance sets it.
 if(V>0&&Q>0&&D>0){let lo=pv,hi=pi;for(let i=0;i<100;i++){const m=(lo+hi)/2,u=b*(oxygen(m,p)-cv),a=pi-u/k;if(D*(a-m)>u)lo=m;else hi=m;}pb=(lo+hi)/2;O=b*(oxygen(pb,p)-cv);pa=pi-O/k;}
 else if(D>0){if(!V&&Q)pa=pv;if(V&&!Q)pb=null;}
 if(V>0&&Q>0&&E>0){C=pcv/(1/k+1/E+1/(b*slope));ca=C/k;cb=pcv-C/(b*slope);}
 else if(E>0&&!V&&Q)ca=pcv;
 if(pa!==null&&ca!==null&&pa+ca>p.dry_gas_pressure_mmHg+1e-8)throw Error("Partial pressures exceed available dry-gas pressure");
 const co=pb===null?null:oxygen(pb,p),cc=cb===null?null:ccv+slope*(cb-pcv);
 const residuals={O2_air_ml_min:V?k*(pi-pa)-O:0,O2_blood_ml_min:Q?b*(co-cv)-O:0,O2_membrane_ml_min:V&&Q?D*(pa-pb)-O:0,CO2_air_ml_min:V?k*ca-C:0,CO2_blood_ml_min:Q?b*(ccv-cc)-C:0,CO2_membrane_ml_min:V&&Q?E*(cb-ca)-C:0};
 if(Object.values(residuals).some(v=>!Number.isFinite(v)||Math.abs(v)>1e-7*Math.max(1,O,C))||O<0||C<0)throw Error("Acinar mass-balance rejection");
 return {ventilation_STPD_L_min:V,perfusion_L_min:Q,V_Q_STPD:Q?V/Q:null,V_Q_state:Q?"finite":V?"unbounded":"undefined",O2_conductance:D,CO2_conductance:E,alveolar_PO2_mmHg:pa,effective_blood_PO2_mmHg:pb,alveolar_PCO2_mmHg:ca,effective_blood_PCO2_mmHg:cb,O2_uptake_ml_min:O,CO2_release_ml_min:C,outlet_O2_ml_dL:co,outlet_CO2_ml_dL:cc,residuals};
}
function solve(p,source=null){
 validate(p);const groups=[0,1].map(i=>{const a=i===0,V=p.ventilation_STPD_L_min*(a?p.ventilation_share_A:1-p.ventilation_share_A),Q=p.perfusion_L_min*(a?p.perfusion_share_A:1-p.perfusion_share_A),scale=(a?p.transfer_share_A:1-p.transfer_share_A)/(a?p.thickness_factor_A:p.thickness_factor_B);return {group:a?"A":"B",...transfer(V,Q,p.O2_conductance_ml_min_mmHg*scale,p.CO2_conductance_ml_min_mmHg*scale,p)};});
 const sum=k=>groups.reduce((s,g)=>s+g[k],0),V=sum("ventilation_STPD_L_min"),Q=sum("perfusion_L_min"),O=sum("O2_uptake_ml_min"),C=sum("CO2_release_ml_min"),mix=k=>Q?groups.reduce((s,g)=>s+(g.perfusion_L_min?g[k]*g.perfusion_L_min:0),0)/Q:null,co=mix("outlet_O2_ml_dL"),cc=mix("outlet_CO2_ml_dL"),audit={ventilation_split_error_L_min:V-p.ventilation_STPD_L_min,perfusion_split_error_L_min:Q-p.perfusion_L_min,O2_mixing_residual_ml_min:Q?10*Q*(co-oxygen(p.venous_PO2_mmHg,p))-O:0,CO2_mixing_residual_ml_min:Q?10*Q*(p.venous_CO2_content_ml_dL-cc)-C:0,max_transfer_residual_ml_min:Math.max(...groups.flatMap(g=>Object.values(g.residuals).map(Math.abs)))};
 if(Object.values(audit).some(v=>!Number.isFinite(v)||Math.abs(v)>1e-7*Math.max(1,V,Q,O,C)))throw Error("Multiscale conservation rejection");
 return {schema:SCHEMA,clinical_validation:false,clinical_navigation_allowed:false,parameter_source:"ASSUMED_RESEARCH",boundary_source:source,parameters:{...p},groups,totals:{ventilation_STPD_L_min:V,perfusion_L_min:Q,V_Q_STPD:Q?V/Q:null,O2_uptake_ml_min:O,CO2_release_ml_min:C,mixed_outlet_O2_ml_dL:co,mixed_outlet_CO2_ml_dL:cc},audit,limitations:["Two abstract parallel groups, not individual acini or segmented microscopic anatomy.","Steady effective well-mixed blood compartment; no capillary transit profile, local RBC kinetics, inert-gas balance or Bohr/Haldane effects.","Independent dilute O2/CO2 balances with fixed dry fresh-gas volume basis. Effective conductances and thickness factors are assumed, not measured DLCO or histology.","One-way fixed boundary input. No feedback to the source breathing or vascular model."]};
}
function fromLobe(row,p,source){if(!row||!p||!source||!Number.isFinite(row.fresh_ventilation_STPD_L_min)||!Number.isFinite(row.mean_perfusion_L_min))throw Error("Verified lobe boundary required");const x=defaults();for(const k of ["dry_gas_pressure_mmHg","inspired_O2_fraction","hemoglobin_g_dL","venous_PO2_mmHg","venous_PCO2_mmHg","venous_CO2_content_ml_dL","CO2_slope_ml_dL_mmHg","P50_mmHg","hill_exponent"])x[k]=p[k];x.ventilation_STPD_L_min=row.fresh_ventilation_STPD_L_min;x.perfusion_L_min=row.mean_perfusion_L_min;const fraction=Math.max(.001,Math.min(1,row.mean_perfusion_L_min/5));x.O2_conductance_ml_min_mmHg*=fraction;x.CO2_conductance_ml_min_mmHg*=fraction;validate(x);return {parameters:x,source:{...source,lobe:row.lobe,source_basis:"Published cycle-mean dry STPD ventilation and pulmonary blood flow",transfer_assumption:"Default effective conductance scaled by Q / assumed 5 L/min reference (bounded 0.001–1); not inferred from anatomy or flow."}};}
return {SCHEMA,defaults,validate,solve,fromLobe};
});
