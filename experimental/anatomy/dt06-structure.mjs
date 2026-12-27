/* DT.06.1 diagnostic only. No alteration to the forward model or thresholds. */
import "./hosted-microcirculation.js";
import "./hosted-micro-fidelity.js";
import "./hosted-dt-anatomy.js";
const M=globalThis.PulmoMicrocirculation,F=globalThis.PulmoMicroFidelity,A=globalThis.PulmoDTAnatomy;
const sum=a=>a.reduce((s,x)=>s+x,0),check=(v,m)=>{if(!v)throw Error(m);};
const gm=a=>Math.exp(sum(a.map(Math.log))/a.length);
const rel=(x,y)=>Math.abs(x-y)/Math.max(Math.abs(x),Math.abs(y),1e-300);
const source={inlet_Pa:15*M.PA_PER_MMHG,outlet_Pa:6*M.PA_PER_MMHG,external_Pa:0,reference_flow_L_min:1};
const factors=["class_mean_radius","class_mean_length","frozen_law_factor","parallel_multiplicity"];
const head=source.inlet_Pa-source.outlet_Pa;
export function frozenAudit(g,R,pin=1,pout=0){
  check(R.length===g.edges.length&&R.every(r=>Number.isFinite(r)&&r>0)&&pin>pout,"Invalid frozen network");
  const C=g.nodes.map(()=>0),initial=g.nodes.map(()=>.5*(pin+pout));
  const P=F.linear(g,R.map(r=>1/r),C,null,null,0,pin,pout,initial),net=C.slice(),energy={};
  for(const e of g.edges){const dp=P[e.a]-P[e.b],q=dp/R[e.id];net[e.a]+=q;net[e.b]-=q;energy[e.kind]=(energy[e.kind]||0)+dp*q;}
  const Qin=net[g.inlet],Qout=-net[g.outlet],power=(pin-pout)*Qin;
  const node=Math.max(0,...net.filter((_,i)=>i!==g.inlet&&i!==g.outlet).map(Math.abs))/Qin;
  const mass=rel(Qin,Qout),powerResidual=rel(power,sum(Object.values(energy)));
  check(Qin>0&&[node,mass,powerResidual].every(x=>Number.isFinite(x)&&x<1e-8),"Frozen conservation failed");
  return {conductance:Qin/(pin-pout),relative_node_residual:node,relative_mass_residual:mass,relative_power_residual:powerResidual,
    class_power_fraction:Object.fromEntries(Object.entries(energy).map(([k,v])=>[k,v/power]))};
}
export function shapley(values,n){
  check(values.length===2**n&&values.every(Number.isFinite),"Invalid attribution table");
  const fact=k=>k<2?1:k*fact(k-1),out=Array(n).fill(0);
  for(let i=0;i<n;i++)for(let m=0;m<2**n;m++)if(!(m&(1<<i))){
    const k=m.toString(2).replaceAll("0","").length;
    out[i]+=fact(k)*fact(n-k-1)/fact(n)*(values[m|(1<<i)]-values[m]);
  }
  check(Math.abs(sum(out)+values[0]-values.at(-1))<1e-10,"Attribution failed closure");
  return out;
}
function prepare(lobe,seed,grid){
  const g=lobe.vascular,m=lobe.metrics,u=F.unit(g,{...F.defaults(),seed,grid,pulse_fraction:0},source,0,null,null);
  const rows=g.edges.map(e=>{const R=u.edges[e.id].resistance_Pa_s_m3;return {kind:e.kind,r:e.radius_um,l:e.length_um,law:R*e.radius_um**4/e.length_um,R};});
  const means=Object.fromEntries(F.K.map(k=>{const a=rows.filter(e=>e.kind===k);return [k,{count:a.length,r:gm(a.map(e=>e.r)),l:gm(a.map(e=>e.l)),law:gm(a.map(e=>e.law))}];}));
  const native=frozenAudit(g,rows.map(e=>e.R),source.inlet_Pa,source.outlet_Pa);
  const nativeError=rel(native.conductance*m.continuous_parallel_scale,m.relative_hydraulic_conductance);
  check(nativeError<2e-6,"Frozen/native reference mismatch");
  const membrane={wall:m.capillary_wall_um2,coverage:(m.capillary_wall_um2-m.unassigned_wall_um2)/m.capillary_wall_um2,
    contact_fraction:m.assigned_contact_um2/(m.capillary_wall_um2-m.unassigned_wall_um2),
    reciprocal_thickness_um_inv:m.scaled_area_over_thickness*1e12/(m.assigned_contact_um2*m.continuous_parallel_scale),
    scale:m.continuous_parallel_scale};
  check(rel(Object.values(membrane).reduce((a,b)=>a*b,1)*1e-12,m.scaled_area_over_thickness)<1e-12,"Membrane closure failed");
  return {g,m,rows,means,native,nativeError,membrane};
}
function pair(l4,l8,seed){
  const a=prepare(l4,seed,4),b=prepare(l8,seed,8);
  check(a.m.assumed_scaled_capillary_blood_ml===b.m.assumed_scaled_capillary_blood_ml,"Blood volume differs");
  const reference=Object.fromEntries(F.K.map(k=>[k,Object.fromEntries(["r","l","law"].map(q=>[q,gm([a.means[k][q],b.means[k][q]])]))]));
  const commonScale=gm([a.m.continuous_parallel_scale,b.m.continuous_parallel_scale]);
  const variants=d=>Array.from({length:8},(_,mask)=>{
    const R=d.rows.map(e=>{const means=d.means[e.kind],ref=reference[e.kind],ratio=(q,bit)=>mask&bit?1:ref[q]/means[q];return e.R*ratio("l",2)*ratio("law",4)/ratio("r",1)**4;});
    return frozenAudit(d.g,R,source.inlet_Pa,source.outlet_Pa);
  });
  const va=variants(a),vb=variants(b);
  const scenario=(d,v,mask)=>v[mask&7].conductance*(mask&8?d.m.continuous_parallel_scale:commonScale);
  const table=Array.from({length:16},(_,mask)=>[scenario(a,va,mask),scenario(b,vb,mask)]);
  const values=table.map(([x,y])=>Math.log(x/y)),contrib=shapley(values,4);
  const nativeRatio=a.m.relative_hydraulic_conductance/b.m.relative_hydraulic_conductance;
  check(rel(Math.exp(values[15]),nativeRatio)<2e-6,"Raw ratio mismatch");
  const describe=d=>({nodes:d.g.nodes.length,edges:d.rows.length,cycles:d.rows.length-d.g.nodes.length+1,unit_conductance_m3_s_Pa:d.native.conductance,
    scale:d.m.continuous_parallel_scale,representative_capillary_volume_um3:d.m.representative_capillary_volume_um3,
    assumed_capillary_blood_ml:d.m.assumed_scaled_capillary_blood_ml,scaled_conductance_m3_s_Pa:d.m.relative_hydraulic_conductance,
    scaled_membrane_index:d.m.scaled_area_over_thickness,scaled_contact_m2:d.m.scaled_contact_m2,membrane_factors:d.membrane,
    class_geometric_means:d.means,class_power_fraction:d.native.class_power_fraction,native_frozen_relative_error:d.nativeError});
  const audit=[...va,...vb];
  return {lobe:l4.lobe,grid4:describe(a),grid8:describe(b),hydraulic_ratio_4_over_8:nativeRatio,
    membrane_ratio_4_over_8:a.m.scaled_area_over_thickness/b.m.scaled_area_over_thickness,
    membrane_log_ratio_terms:Object.fromEntries(Object.keys(a.membrane).map(k=>[k,Math.log(a.membrane[k]/b.membrane[k])])),
    hydraulic_log_attribution:{topology_and_within_class_residual:values[0],...Object.fromEntries(factors.map((k,i)=>[k,contrib[i]])),total:values[15]},
    scenario_conductances:table,max_frozen_node_residual:Math.max(...audit.map(v=>v.relative_node_residual)),
    max_frozen_mass_residual:Math.max(...audit.map(v=>v.relative_mass_residual)),max_frozen_power_residual:Math.max(...audit.map(v=>v.relative_power_residual))};
}
export function diagnose(seed){
  check(Number.isSafeInteger(seed)&&seed>0&&seed<=999999,"Invalid seed");
  const a=A.build({...A.defaults(),seed,grid:4}),b=A.build({...A.defaults(),seed,grid:8});
  check(JSON.stringify(A.coefficients(a))===JSON.stringify(A.coefficients(b)),"Fixed physical bed changed");
  const lobes=a.lobes.map((l,i)=>pair(l,b.lobes[i],seed));
  const values=Array.from({length:16},(_,mask)=>Math.log(sum(lobes.map(l=>l.scenario_conductances[mask][0]))/sum(lobes.map(l=>l.scenario_conductances[mask][1]))));
  const contrib=shapley(values,4),ratio=a.totals.hydraulic_conductance/b.totals.hydraulic_conductance;
  check(rel(Math.exp(values[15]),ratio)<2e-6,"Aggregate native ratio mismatch");
  return {seed,physical_coefficients_invariant:true,hydraulic_ratio_4_over_8:ratio,
    membrane_ratio_4_over_8:a.totals.area_over_thickness/b.totals.area_over_thickness,contact_ratio_4_over_8:a.totals.contact_m2/b.totals.contact_m2,
    hydraulic_log_attribution:{topology_and_within_class_residual:values[0],...Object.fromEntries(factors.map((k,i)=>[k,contrib[i]])),total:values[15]},
    lobes};
}
export const canonicalSeeds=[2317,2346,2375];
export const sensitivitySeeds=[101,997,4099,7927,12011,65521];
export function evidence(seeds=[...canonicalSeeds,...sensitivitySeeds]){
  return {schema:"pulmo.dt06-structural-diagnostic/1",baseline:"297e472cfe47e8cdd73ec5bd968e258c40e777b1",clinical_validated:false,
    forward_model_modified:false,thresholds_modified:false,reference_boundary_mmHg:{inlet:15,outlet:6,external:0},canonical_seeds:canonicalSeeds,sensitivity_seeds:sensitivitySeeds,
    interpretation:"Frozen nonlinear steady-state resistances, factorial log-ratio attribution with common geometric class means and continuous scaling; residual includes connectivity AND within-class heterogeneity. Hybrid variants are algebraic diagnostics, not physically realizable interventions or independent physiological evidence. Distinct generated topologies, not mesh refinement. Extra seeds are sensitivity examples, not population samples.",
    results:seeds.map(diagnose)};
}
