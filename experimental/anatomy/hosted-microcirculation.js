/* PM.01–10: deterministic representative pulmonary microvascular plexus.
 * All generated vessel geometry/parameters are research assumptions.
 * SI hydraulics; source-linked R6 boundary remains read-only. */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoMicrocirculation=api;})(globalThis,function(){
"use strict";
const L=["LUL","LLL","RUL","RML","RLL"],K=["artery","arteriole","capillary","venule","vein"],PA_PER_MMHG=133.322387415,TO_L_MIN=60000,check=(ok,m)=>{if(!ok)throw Error(m);},finite=Number.isFinite,hash=x=>typeof x==="string"&&/^[a-f0-9]{64}$/.test(x),clamp=(v,a,b)=>Math.max(a,Math.min(b,v)),sum=a=>a.reduce((s,v)=>s+v,0);
const defaults=()=>({target:"all",viscosity_mPa_s:3.5,arteriole_radius_factor:1,capillary_radius_factor:1,venule_radius_factor:1,distension_per_kPa:.10,recruitment_floor:.20,recruitment_threshold_Pa:200,recruitment_width_Pa:1200});
const bounds={viscosity_mPa_s:[1.5,6],arteriole_radius_factor:[.5,1.5],capillary_radius_factor:[.5,1.5],venule_radius_factor:[.5,1.5],distension_per_kPa:[0,.25],recruitment_floor:[.05,1],recruitment_threshold_Pa:[0,2000],recruitment_width_Pa:[500,3000]};
function parameters(p){check(p&&["all",...L].includes(p.target)&&Object.keys(p).length===Object.keys(bounds).length+1,"Invalid microvascular configuration");for(const [k,[a,b]] of Object.entries(bounds))check(finite(p[k])&&p[k]>=a&&p[k]<=b,"Invalid "+k);return {...p};}
// A bifurcating feeder/drain, with cross-connected capillary grid; all edge
// lengths are derived from the generated Cartesian geometry (micrometres).
function topology(){
 const nodes=[],edges=[],node=(kind,x,y,z)=>{const id=nodes.length;nodes.push({id,kind,position_um:[x,y,z]});return id;},edge=(kind,a,b,radius)=>{const id=edges.length,length=Math.hypot(...nodes[a].position_um.map((v,i)=>v-nodes[b].position_um[i]));edges.push({id,kind,a,b,length_um:length,radius_um:radius});return id;};
 const arterial=node("artery",-590,0,0),ar=node("artery",-430,0,0);edge("artery",arterial,ar,48);
 const aa=[],vv=[],ys=[-135,-45,45,135];for(let pair=0;pair<2;pair++){const a=node("arteriole",-300,(pair?1:-1)*90,0);edge("arteriole",ar,a,25);for(let n=0;n<2;n++){const i=2*pair+n,q=node("arteriole",-175,ys[i],0);edge("arteriole",a,q,13*(1+.035*(i-1.5)));aa.push(q);}}
 const grid=[];for(let i=0;i<4;i++){const row=[];for(let j=0;j<4;j++)row.push(node("capillary",-90+60*j,ys[i],((i+j)%2?1:-1)*12));grid.push(row);}
 for(let i=0;i<4;i++){edge("capillary",aa[i],grid[i][0],4*(1+.045*(i-1.5)));for(let j=0;j<3;j++)edge("capillary",grid[i][j],grid[i][j+1],4*(1+.045*(i-1.5)+.02*(j-1)));if(i<3)for(let j=0;j<4;j++)edge("capillary",grid[i][j],grid[i+1][j],3.7*(1+.025*(j-1.5)));}
 const vr=node("vein",430,0,0),venous=node("vein",590,0,0);edge("vein",vr,venous,53);
 for(let pair=0;pair<2;pair++){const v=node("venule",300,(pair?1:-1)*90,0);edge("venule",v,vr,28);for(let n=0;n<2;n++){const i=2*pair+n,q=node("venule",175,ys[i],0);edge("venule",q,v,15*(1-.025*(i-1.5)));vv.push(q);edge("capillary",grid[i][3],q,4*(1+.025*(i-1.5)));}}
 return {schema:"pulmo.representative-vascular-plexus/1",coordinate_system:"GENERATED_UM_NOT_CT",nodes,edges,inlet:arterial,outlet:venous};
}
function verifyTopology(g){
 check(g&&Array.isArray(g.nodes)&&g.nodes.length>=2&&g.nodes.length<=96&&Array.isArray(g.edges)&&g.edges.length>=1&&g.edges.length<=300&&Number.isInteger(g.inlet)&&Number.isInteger(g.outlet)&&g.inlet!==g.outlet&&g.nodes[g.inlet]&&g.nodes[g.outlet],"Invalid topology");
 const adj=g.nodes.map(()=>[]),seen=new Set();for(const [i,n] of g.nodes.entries())check(n.id===i&&K.includes(n.kind)&&Array.isArray(n.position_um)&&n.position_um.length===3&&n.position_um.every(finite),"Invalid generated node");
 for(const [i,e] of g.edges.entries()){const key=[e.a,e.b].sort((a,b)=>a-b).join(":");check(e.id===i&&K.includes(e.kind)&&g.nodes[e.a]&&g.nodes[e.b]&&e.a!==e.b&&!seen.has(key)&&finite(e.length_um)&&e.length_um>0&&finite(e.radius_um)&&e.radius_um>0,"Invalid generated vessel");seen.add(key);adj[e.a].push(e.b);adj[e.b].push(e.a);}
 const reached=new Set([g.inlet]),queue=[g.inlet];for(const u of queue)for(const v of adj[u])if(!reached.has(v)){reached.add(v);queue.push(v);}check(reached.size===g.nodes.length,"Disconnected generated topology");return true;
}
function edgeState(e,pa,pb,external,p){
 const mu=p.viscosity_mPa_s*.001,Lm=e.length_um*1e-6,factor=e.kind==="arteriole"?p.arteriole_radius_factor:e.kind==="capillary"?p.capillary_radius_factor:e.kind==="venule"?p.venule_radius_factor:1,tm=(pa+pb)/2-external;
 const distension=clamp(1+p.distension_per_kPa*(tm-1000)/1000,.60,1.60),radius=e.radius_um*1e-6*factor*distension;
 const recruitment=e.kind==="capillary"?p.recruitment_floor+(1-p.recruitment_floor)*clamp((tm-p.recruitment_threshold_Pa)/p.recruitment_width_Pa,0,1):1;
 const conductance=Math.PI*radius**4*recruitment/(8*mu*Lm);
 check(finite(conductance)&&conductance>0,"Nonpositive conductance");return {radius,conductance,recruitment,tm,mu,Lm};
}
// Dirichlet graph Laplacian: Cholesky on normalized positive conductances.
// A distinct node residual and power audit follows each nonlinear solve.
function linear(g,C,inlet,outlet){
 const idx=new Int16Array(g.nodes.length);idx.fill(-1);let n=0;for(let i=0;i<idx.length;i++)if(i!==g.inlet&&i!==g.outlet)idx[i]=n++;
 const A=new Float64Array(n*n),b=new Float64Array(n),scale=Math.max(...C),boundary=i=>i===g.inlet?inlet:outlet;
 for(const e of g.edges){const c=C[e.id]/scale,i=idx[e.a],j=idx[e.b];if(i>=0){A[i*n+i]+=c;if(j>=0)A[i*n+j]-=c;else b[i]+=c*boundary(e.b);}if(j>=0){A[j*n+j]+=c;if(i>=0)A[j*n+i]-=c;else b[j]+=c*boundary(e.a);}}
 for(let i=0;i<n;i++)for(let j=0;j<=i;j++){let v=A[i*n+j];for(let k=0;k<j;k++)v-=A[i*n+k]*A[j*n+k];if(i===j){check(v>0&&finite(v),"Hydraulic network matrix not positive definite");A[i*n+j]=Math.sqrt(v);}else A[i*n+j]=v/A[j*n+j];}
 const u=new Float64Array(n);for(let i=0;i<n;i++){let v=b[i];for(let j=0;j<i;j++)v-=A[i*n+j]*u[j];u[i]=v/A[i*n+i];}
 for(let i=n-1;i>=0;i--){let v=u[i];for(let j=i+1;j<n;j++)v-=A[j*n+i]*u[j];u[i]=v/A[i*n+i];}
 return Array.from(idx,(j,i)=>j<0?boundary(i):u[j]);
}
function solveUnit(g,p,source){
 const {inlet_Pa:pin,outlet_Pa:pout,external_Pa:ext}=source;
 check([pin,pout,ext].every(v=>finite(v)&&Math.abs(v)<=50000),"Invalid pressure boundary");
 if(pin<=pout)return {state:"NO_FORWARD_PRESSURE_HEAD",inlet_flow_m3_s:0,outlet_flow_m3_s:0,node_pressure_Pa:null,edges:null,capillary_volume_m3:null,capillary_residence_s:null,capillary_recruitment:null,unit_resistance_Pa_s_m3:null,audit:null,iterations:0};
 let pressure=g.nodes.map(n=>pin+(pout-pin)*clamp((n.position_um[0]-g.nodes[g.inlet].position_um[0])/Math.max(1,g.nodes[g.outlet].position_um[0]-g.nodes[g.inlet].position_um[0]),0,1)),states,iterations=0,converged=false;
 pressure[g.inlet]=pin;pressure[g.outlet]=pout;
 const tolerance=1e-8*Math.max(1,pin-pout);
 for(let i=0;i<100;i++){
  states=g.edges.map(e=>edgeState(e,pressure[e.a],pressure[e.b],ext,p));
  const next=linear(g,states.map(x=>x.conductance),pin,pout),err=Math.max(...next.map((x,j)=>Math.abs(x-pressure[j])));iterations=i+1;
  if(err<=tolerance){pressure=next;converged=true;break;}pressure=next.map((x,j)=>.5*x+.5*pressure[j]);
 }
 check(converged,"Pressure-dependent vessel solve did not converge");
 // Re-evaluate the *final* constitutive law and independent flux balance.
 states=g.edges.map(e=>edgeState(e,pressure[e.a],pressure[e.b],ext,p));const net=new Float64Array(g.nodes.length),stagePower=Object.fromEntries(K.map(k=>[k,0])),rows=g.edges.map(e=>{
  const s=states[e.id],dp=pressure[e.a]-pressure[e.b],q=s.conductance*dp;net[e.a]+=q;net[e.b]-=q;stagePower[e.kind]+=dp*q;
  const volume=Math.PI*s.radius*s.radius*s.Lm*s.recruitment,velocity=q/(Math.PI*s.radius*s.radius*s.recruitment),shear=4*s.mu*Math.abs(q/s.recruitment)/(Math.PI*s.radius**3),re=1060*Math.abs(velocity)*2*s.radius/s.mu;
  check([q,volume,velocity,shear,re].every(finite)&&Math.abs(shear-Math.abs(dp)*s.radius/(2*s.Lm))<=1e-8*Math.max(1,shear),"Vessel law discrepancy");
  return {flow_m3_s:q,pressure_drop_Pa:dp,radius_um:s.radius*1e6,recruited_fraction:s.recruitment,transmural_Pa:s.tm,velocity_m_s:velocity,wall_shear_Pa:shear,volume_m3:volume,resistance_Pa_s_m3:1/s.conductance,reynolds:re,power_W:dp*q};
 });
 const Q=net[g.inlet],out=-net[g.outlet],maxFlux=Math.max(...rows.map(x=>Math.abs(x.flow_m3_s)),Q),maxResidual=Math.max(0,...Array.from(net,(v,i)=>i===g.inlet||i===g.outlet?0:Math.abs(v))),flowError=Math.abs(Q-out),power=sum(Object.values(stagePower)),powerError=Math.abs((pin-pout)*Q-power);
 check(Q>0&&out>0&&maxResidual<=1e-6*maxFlux+1e-24&&flowError<=1e-6*maxFlux+1e-24&&powerError<=1e-6*Math.max(power,(pin-pout)*Q)+1e-24&&pressure.every(v=>v>=pout-1e-5&&v<=pin+1e-5),"Hydraulic conservation or pressure bounds failed");
 const cap=rows.filter((_,i)=>g.edges[i].kind==="capillary"),volume=sum(cap.map(x=>x.volume_m3));
 return {state:"SOLVED",inlet_flow_m3_s:Q,outlet_flow_m3_s:out,node_pressure_Pa:pressure,edges:rows,capillary_volume_m3:volume,capillary_residence_s:volume/Q,capillary_recruitment:cap.length?sum(cap.map(x=>x.recruited_fraction))/cap.length:null,unit_resistance_Pa_s_m3:(pin-pout)/Q,stage_power_W:stagePower,audit:{max_node_residual_m3_s:maxResidual,inlet_outlet_error_m3_s:flowError,power_residual_W:powerError,max_relative_node_residual:maxResidual/maxFlux,max_relative_power_residual:powerError/Math.max(power,1e-30)},iterations};
}
// Source contract contains the exact R6 times, heads, and Q, not a CT-derived head.
// The source downstream pressure is the parent effective outlet, not local vein pressure.
function fromR6(m,identity){
 check(m?.gas&&m.gas.frames.length===m.frames.length&&hash(identity?.ct_sha256)&&hash(identity?.respiration_sha256)&&hash(identity?.cardiopulmonary_sha256),"Verified R6 cardiopulmonary boundary required");
 const g=m.gas,p=g.parameters;
 return boundary({schema:"pulmo.microvascular-boundary/1",kind:"R6_READ_ONLY_BOUNDARY",source:{ct_sha256:identity.ct_sha256,respiration_sha256:identity.respiration_sha256,cardiopulmonary_sha256:identity.cardiopulmonary_sha256},frames:m.frames.map((f,i)=>({time_s:f.time_s,lobes:L.map((l,j)=>({inlet_Pa:p.pulmonary_arterial_pressure_Pa,outlet_Pa:g.frames[i].effective_downstream_pressure_Pa[j],external_Pa:f.alveolar_pressure_Pa[j],reference_flow_L_min:g.frames[i].regional_perfusion_L_min[j]}))}))});
}
function assumedBoundary({arterial_mmHg=15,venous_mmHg=6,reference_L_min=5,alveolar_swing_Pa=350,period_s=4}={}){
 check([arterial_mmHg,venous_mmHg,reference_L_min,alveolar_swing_Pa,period_s].every(finite)&&venous_mmHg>=0&&arterial_mmHg<=60&&arterial_mmHg>venous_mmHg&&reference_L_min>0&&reference_L_min<=20&&alveolar_swing_Pa>=0&&alveolar_swing_Pa<=5000&&period_s>=.5&&period_s<=20,"Invalid assumed pressure/flow boundary");
 const weights=[.18,.22,.18,.12,.30],pin=arterial_mmHg*PA_PER_MMHG,pv=venous_mmHg*PA_PER_MMHG,frames=Array.from({length:41},(_,i)=>({time_s:i*period_s/40,lobes:L.map((_,j)=>{const ext=alveolar_swing_Pa*(1-Math.cos(2*Math.PI*i/40))/2*(.85+.075*j),outlet=Math.max(pv,ext);return {inlet_Pa:pin,outlet_Pa:outlet,external_Pa:ext,reference_flow_L_min:reference_L_min*weights[j]*Math.max(0,pin-outlet)/(pin-pv)};})}));
 return boundary({schema:"pulmo.microvascular-boundary/1",kind:"ASSUMED_RESEARCH_BOUNDARY",source:null,assumptions:{arterial_mmHg,venous_mmHg,reference_L_min,alveolar_swing_Pa,period_s,regional_flow_shares:weights},frames});
}
function boundary(b){
 check(b?.schema==="pulmo.microvascular-boundary/1"&&["ASSUMED_RESEARCH_BOUNDARY","R6_READ_ONLY_BOUNDARY"].includes(b.kind)&&Array.isArray(b.frames)&&b.frames.length>=2&&b.frames.length<=201,"Invalid pressure boundary contract");
 if(b.kind==="R6_READ_ONLY_BOUNDARY")check(hash(b.source?.ct_sha256)&&hash(b.source?.respiration_sha256)&&hash(b.source?.cardiopulmonary_sha256),"Unlinked R6 boundary identity");
 else check(b.source===null,"Assumed boundary cannot carry source identity");
 for(const [i,f] of b.frames.entries()){check(finite(f.time_s)&&(!i?f.time_s===0:f.time_s>b.frames[i-1].time_s)&&f.time_s<=120&&Array.isArray(f.lobes)&&f.lobes.length===5,"Invalid boundary time grid");for(const x of f.lobes){check([x.inlet_Pa,x.outlet_Pa,x.external_Pa].every(v=>finite(v)&&Math.abs(v)<=50000)&&finite(x.reference_flow_L_min)&&x.reference_flow_L_min>=0&&x.reference_flow_L_min<=10000&&(x.inlet_Pa>x.outlet_Pa||x.reference_flow_L_min<=1e-10),"Incompatible parent pressure/flow boundary");}}
 return b;
}
function solve(b,scenario=defaults(),progress=()=>{}){
 boundary(b);const p=parameters(scenario),base=defaults(),g=topology();verifyTopology(g);
 // At the highest positive reference flow for each lobe, the *baseline*
 // representative network defines a continuous parallel scaling factor.
 // It stays fixed for every frame and every perturbation. No vessel count is inferred.
 const anchors=L.map((l,j)=>{let i=-1;for(let k=0;k<b.frames.length;k++){const x=b.frames[k].lobes[j];if(x.reference_flow_L_min>0&&x.inlet_Pa>x.outlet_Pa&&(i<0||x.reference_flow_L_min>b.frames[i].lobes[j].reference_flow_L_min))i=k;}
  if(i<0)return {lobe:l,state:"NO_POSITIVE_REFERENCE_ANCHOR",frame_index:null,scale:null};
  const source=b.frames[i].lobes[j],u=solveUnit(g,base,source),scale=source.reference_flow_L_min/(u.inlet_flow_m3_s*TO_L_MIN);check(finite(scale)&&scale>0,"Invalid parallel scale");return {lobe:l,state:"REFERENCE_FLOW_SCALE",frame_index:i,time_s:b.frames[i].time_s,reference_flow_L_min:source.reference_flow_L_min,baseline_unit_flow_m3_s:u.inlet_flow_m3_s,scale};});
 const result=[];let maxNode=0,maxPower=0;
 for(const [i,f] of b.frames.entries()){
  const lobes=f.lobes.map((x,j)=>{const a=anchors[j],affected=(p.target==="all"||p.target===L[j])&&Object.keys(bounds).some(k=>p[k]!==base[k]),u=solveUnit(g,affected?p:base,x),neutral=affected?solveUnit(g,base,x):u;for(const z of [u,neutral])if(z.audit){maxNode=Math.max(maxNode,z.audit.max_relative_node_residual);maxPower=Math.max(maxPower,z.audit.max_relative_power_residual);}
   const scaleFlow=z=>a.scale!==null?z.inlet_flow_m3_s*a.scale*TO_L_MIN:z.state==="NO_FORWARD_PRESSURE_HEAD"?0:null,Q=scaleFlow(u),Q0=scaleFlow(neutral);
   const vol=a.scale!==null&&u.capillary_volume_m3!==null?u.capillary_volume_m3*a.scale*1e6:null;check([Q,Q0,vol].every(v=>v===null||finite(v)),"Scaled microvascular output overflow");
   return {lobe:L[j],reference_flow_L_min:x.reference_flow_L_min,baseline_flow_L_min:Q0,modeled_flow_L_min:Q,flow_difference_L_min:Q===null?null:Q-x.reference_flow_L_min,scenario_delta_L_min:Q===null||Q0===null?null:Q-Q0,modeled_lobar_resistance_Pa_s_m3:Q>0?(x.inlet_Pa-x.outlet_Pa)*TO_L_MIN/Q:null,scaled_capillary_volume_ml:vol,baseline_capillary_recruitment:neutral.capillary_recruitment,baseline_capillary_residence_s:neutral.capillary_residence_s,unit:u};});
  const total=key=>lobes.every(v=>v[key]!==null)?sum(lobes.map(v=>v[key])):null;result.push({time_s:f.time_s,lobes,reference_total_L_min:sum(lobes.map(v=>v.reference_flow_L_min)),baseline_total_L_min:total("baseline_flow_L_min"),modeled_total_L_min:total("modeled_flow_L_min")});
  if(i%10===0||i===b.frames.length-1)progress(i+1,b.frames.length);
 }
 const dt=b.frames.at(-1).time_s,mean=values=>values.some(x=>x===null)?null:sum(values.slice(1).map((v,i)=>v*(result[i+1].time_s-result[i].time_s)))/dt;
 return {schema:"pulmo.microcirculation-experiment/1",parameter_source:"ASSUMED_RESEARCH",clinical_validated:false,clinical_navigation_allowed:false,boundary:b,topology:g,parameters:p,reference_parameters:base,anchors,frames:result,cycle:{mean_reference_flow_L_min:mean(result.map(f=>f.reference_total_L_min)),mean_baseline_flow_L_min:mean(result.map(f=>f.baseline_total_L_min)),mean_modeled_flow_L_min:mean(result.map(f=>f.modeled_total_L_min)),lobes:L.map((l,j)=>({lobe:l,mean_reference_flow_L_min:mean(result.map(f=>f.lobes[j].reference_flow_L_min)),mean_baseline_flow_L_min:mean(result.map(f=>f.lobes[j].baseline_flow_L_min)),mean_modeled_flow_L_min:mean(result.map(f=>f.lobes[j].modeled_flow_L_min))}))},audit:{max_relative_node_residual:maxNode,max_relative_power_residual:maxPower},limitations:["Generated circular, rigid-at-each-solve tube network, not patient microvascular geometry. No CT topology extension or confirmed artery–vein connections.","Effective Newtonian viscosity; no red-cell phase separation, Fåhræus–Lindqvist model, pulsatile inertia, wave propagation or pressure-volume compliance dynamics.","Bounded pressure-dependent instantaneous distension and fractional capillary conductance recruitment are assumed constitutive laws, not measured recruitment or actual capillary counts.","The continuous lobe scale matches baseline reference flow at one positive anchor frame and is fixed thereafter. It is not a measured vessel count. Parent R6 pressures and flows are immutable; no feedback or gas-transfer update.","Capillary residence is representative capillary blood-volume divided by throughflow, not RBC path transit or oxygen transfer. Tube wall shear and Reynolds numbers are model proxies. Clinical and independent external validation pending."]};
}
// Source CT endpoint references, deliberately separate from the generated network.
function sourceContext(model,lobe){
 const j=L.indexOf(lobe)+1;check(j>0&&hash(model?.ct)&&hash(model?.graphSha)&&hash(model?.atlasSha),"Verified source graph identity required");
 const nets={};for(const kind of ["artery","vein"]){const g=model.networks?.[kind];if(!g)continue;const endpoints=[];for(let i=0;i<g.nodes_ijk.length;i++)if(g.node_lobes[i]===j&&g.degrees[i]===1&&!g.seam_nodes[i])endpoints.push(i);
  const local=g.edges.filter(([a,b])=>g.node_lobes[a]===j&&g.node_lobes[b]===j&&!g.seam_nodes[a]&&!g.seam_nodes[b]),stride=Math.max(1,Math.ceil(local.length/3000));nets[kind]={g,endpoints,edges:local.filter((_,i)=>i%stride===0),eligible_edges:local.length};}
 return {lobe,ct_sha256:model.ct,atlas_sha256:model.atlasSha,graph_sha256:model.graphSha,nets};
}
function endpoint(ctx,kind,id){
 const n=ctx.nets[kind];check(Number.isSafeInteger(id)&&n?.endpoints.includes(id),"Select a unique same-lobe, degree-one, non-seam source endpoint");const g=n.g;
 return {network:kind,node_id:id,lobe:ctx.lobe,ras_mm:g.nodes_ras_mm[id].slice(),ijk:g.nodes_ijk[id].slice(),radius_proxy_mm:g.radii_mm[id],source_mask_sha256:g.mask.sha256,relationship:"SOURCE_ENDPOINT_REFERENCE_ONLY_NO_MICRO_CONNECTION"};
}
return Object.freeze({L,K,PA_PER_MMHG,TO_L_MIN,defaults,parameters,topology,verifyTopology,solveUnit,linear,fromR6,assumedBoundary,boundary,solve,sourceContext,endpoint});
});
