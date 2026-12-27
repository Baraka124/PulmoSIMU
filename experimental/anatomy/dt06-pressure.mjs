import './hosted-microcirculation.js';
import './hosted-micro-fidelity.js';
import './hosted-dt-anatomy.js';
const M=globalThis.PulmoMicrocirculation,F=globalThis.PulmoMicroFidelity,A=globalThis.PulmoDTAnatomy;
const mm=M.PA_PER_MMHG, sum=a=>a.reduce((s,x)=>s+x,0);
function check(ok,msg){if(!ok)throw Error(msg)}
// Quasi-steady pressure response. Each bed retains a fixed population
// calibrated to recruited capillary volume at its own reference state.
export function pressureClosure({seed=2317,grid=8}={}){
 const build=grid=>A.build({...A.defaults(),seed,grid});
 const geometry=build(grid),anchor=A.coefficients(geometry);
 const params={...F.defaults(),grid,seed,pulse_fraction:0};
 function solve({vascular:g},pin,pout,ext){
  const u=F.unit(g,params,{inlet_Pa:pin*mm,outlet_Pa:pout*mm,external_Pa:ext*mm,reference_flow_L_min:1},0,null,null);
  const net=g.nodes.map(()=>0);
  let power=0,volume=0;
  for(const e of g.edges){
   const x=u.edges[e.id],q=x.flow_m3_s;
   net[e.a]+=q;net[e.b]-=q;
   power+=q*q*x.resistance_Pa_s_m3;
   if(e.kind==='capillary')volume+=Math.PI*x.radius_um**2*e.length_um*x.recruitment*1e-12;
  }
  const Q=net[g.inlet],head=(pin-pout)*mm;
  const residual=Math.max(Math.abs(Q+net[g.outlet])/Q,Math.abs(1-power/(head*Q)),
    ...net.map((q,i)=>i===g.inlet||i===g.outlet?0:Math.abs(q)/Q));
  check(Q>0&&volume>0&&residual<2e-5&&Math.abs(volume/u.geometric_capillary_volume_m3/1e6-1)<1e-10,'Pressure audit failed');
  return {G:Q/head,volume,residual,recruitment:u.capillary_recruitment};
 }
 const refs=geometry.lobes.map(l=>solve(l,15,6,0));
 return function evaluate(pin,pout,external){
  check([pin,pout,external].every(Number.isFinite)&&pin>pout&&pin-pout>=0.1&&pin-pout<=40&&pout-external>=-10&&pin-external<=40,'Outside forward pressure domain (mmHg)');
  const lobes=geometry.lobes.map((l,i)=>{
   const u=solve(l,pin,pout,external),r=refs[i],a=anchor[i];
   const copies=a.reference_capillary_blood_ml/r.volume;
   const volume=copies*u.volume,relative=u.G/r.G;
   // Preserve the fixed physical bed conductance at the common anchor.
   // Return independent absolute scaling diagnostics alongside the factor.
   return {lobe:l.lobe,hydraulic_conductance_factor:a.hydraulic_conductance_factor*relative,
    response:relative,capillary_ml:volume,transfer_from_reservoir_ml:volume-a.reference_capillary_blood_ml,
    raw_G:u.G*l.metrics.continuous_parallel_scale,volume_scaled_G:u.G*copies,
    recruitment:u.recruitment,residual:u.residual};
  });
  const total=k=>sum(lobes.map(l=>l[k]));
  const factor=total('hydraulic_conductance_factor');
  check(factor>0&&Number.isFinite(factor)&&Math.abs(total('capillary_ml')-total('transfer_from_reservoir_ml')-geometry.totals.reference_capillary_blood_ml)<1e-9,'Volume accounting failed');
  return {seed,grid,pin,pout,external,lobes,factor,relative_resistance:1/factor,
   capillary_ml:total('capillary_ml'),transfer_from_reservoir_ml:total('transfer_from_reservoir_ml'),
   raw_G:total('raw_G'),volume_scaled_G:total('volume_scaled_G'),max_residual:Math.max(...lobes.map(l=>l.residual))};
 };
}
