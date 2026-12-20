/* AR.13–14: independent browser verifier of immutable two-grid evidence. */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoHostedTemporalAudit=api;})(typeof globalThis!=="undefined"?globalThis:this,function(){
 const lobes=["LUL","LLL","RUL","RML","RLL"],limits={volume_reference_fraction:.01,flow_peak_fraction:.10,mapped_volume_fraction:.01,tracheal_pressure_scale_fraction:.05},vectors=["volume_ml","flow_L_s","pleural_pressure_Pa","alveolar_pressure_Pa","effective_resistance_Pa_s_m3","mapped_fraction"],scalars=["time_s","total_flow_L_s","pressure_trachea_Pa","pressure_balance_residual_Pa"];
 const finite=Number.isFinite,close=(a,b,tol=1e-8,rel=1e-8)=>finite(a)&&finite(b)&&Math.abs(a-b)<=tol+rel*Math.abs(b),sum=x=>x.reduce((a,b)=>a+b,0),pair=(a,b)=>a.map((x,i)=>[x,b[i]]),keys=(x,ks)=>x&&typeof x==="object"&&Object.keys(x).length===ks.length&&ks.every(k=>Object.hasOwn(x,k)),require=x=>{if(!x)throw Error("Invalid temporal audit evidence");};
 const same=(a,b)=>typeof a==="string"?a===b:typeof a==="number"?close(a,b):keys(b,Object.keys(a))&&Object.keys(a).every(k=>same(a[k],b[k]));
 function alternateSteps(p){const b=p.mechanics,n=b.steps_per_cycle;return n*2<=200&&n*2*b.cycles<=1000?n*2:Math.max(40,Math.floor(n/2));}
 function primaryFrames(d){const refs=lobes.map(l=>d.parameters.mechanics.lobes[l].reference_gas_volume_ml);return d.last_cycle.frames.map(row=>{
  const m=row.deformation,t=row.volume_ml.map((v,i)=>(v-refs[i])/refs[i]),err=m.achieved_voxel_center_volume_fraction.map((x,i)=>x-t[i]);
  require(t.every((x,i)=>close(x,row.volume_change_fraction[i])&&close(x,m.target_volume_fraction[i])&&close(err[i],m.residual_fraction[i]))&&close(Math.max(...err.map(Math.abs)),m.max_abs_residual_fraction));
  return Object.fromEntries([...scalars,...vectors].map(k=>[k,k==="mapped_fraction"?m.achieved_voxel_center_volume_fraction:row[k]]));
 });}
 function balance(rows,p,n){const b=p.mechanics,dt=b.period_s/n;
  require(Number.isInteger(n)&&n>=40&&n<=200&&n*b.cycles<=1000&&Array.isArray(rows)&&rows.length===n+1);
  let vol=0,flow=0,pressure=0,cyc=0;const inspired=Array(5).fill(0),expired=Array(5).fill(0),fraction=p.inspiration_fraction??.5;
  for(const [i,f] of rows.entries()){
   require(keys(f,[...vectors,...scalars])&&scalars.every(k=>finite(f[k]))&&vectors.every(k=>Array.isArray(f[k])&&f[k].length===5&&f[k].every(finite))&&close(f.time_s,i*dt,1e-9,0));
   const phase=(i%n)/n,angle=Math.PI*(phase<=fraction?phase/fraction:1+(phase-fraction)/(1-fraction));
   const total=sum(f.flow_L_s),tr=b.airway_opening_pressure_Pa-b.central_resistance_Pa_s_m3*total*.001;
   require(close(f.pressure_trachea_Pa,tr,1e-7)&&Math.abs(total-f.total_flow_L_s)<=1e-9);
   flow=Math.max(flow,Math.abs(total-f.total_flow_L_s));let pres=0,scale=Math.max(1,Math.abs(b.airway_opening_pressure_Pa));
   for(const [j,l] of lobes.entries()){
    const q=f.flow_L_s[j],v=f.volume_ml[j],m=f.mapped_fraction[j],r=f.effective_resistance_Pa_s_m3[j],a=b.lobes[l],pleural=-b.pleural_pressure_swing_Pa*(1-Math.cos(angle))*a.regional_effort_factor/2,alv=pleural+(v-a.reference_gas_volume_ml)/a.compliance_ml_Pa,expected=a.resistance_Pa_s_m3*(1+m)**(p.feedback.length_exponent-4*p.feedback.radius_exponent);
    require(v>0&&v<=2*a.reference_gas_volume_ml+1e-7&&m>-1&&r>0&&close(f.pleural_pressure_Pa[j],pleural,1e-7)&&close(f.alveolar_pressure_Pa[j],alv,1e-7)&&close(r,expected,1e-5));
    const drop=r*q*.001;pres=Math.max(pres,Math.abs(f.pressure_trachea_Pa-f.alveolar_pressure_Pa[j]-drop));scale=Math.max(scale,Math.abs(drop),Math.abs(f.alveolar_pressure_Pa[j]));
    if(i){const error=Math.abs(v-rows[i-1].volume_ml[j]-q*dt*1000);vol=Math.max(vol,error);inspired[j]+=Math.max(q,0)*dt*1000;expired[j]+=Math.max(-q,0)*dt*1000;}
   }
   require(close(pres,f.pressure_balance_residual_Pa,1e-7)&&pres<=2e-5*scale+1e-7);pressure=Math.max(pressure,pres);
  }
  for(let j=0;j<5;j++)cyc=Math.max(cyc,Math.abs(inspired[j]-expired[j]-(rows.at(-1).volume_ml[j]-rows[0].volume_ml[j])));
  require(vol<=1e-6&&cyc<=1e-6);
  return {max_discrete_volume_error_ml:vol,max_flow_sum_error_L_s:flow,max_pressure_balance_error_Pa:pressure,max_cycle_balance_error_ml:cyc,inspired_ml:Object.fromEntries(pair(lobes,inspired)),expired_ml:Object.fromEntries(pair(lobes,expired))};
 }
 function comparison(primary,alternate,p){const b=p.mechanics,[coarse,fine]=primary.length<alternate.length?[primary,alternate]:[alternate,primary],dv=Array(5).fill(0),dq=Array(5).fill(0),dm=Array(5).fill(0);let dp=0,j=0;
  for(const f of coarse){while(j<fine.length-2&&fine[j+1].time_s<f.time_s)j++;const a=fine[j],z=fine[j+1],w=Math.max(0,Math.min(1,(f.time_s-a.time_s)/(z.time_s-a.time_s))),mix=(x,y)=>x+(y-x)*w;
   for(let k=0;k<5;k++){dv[k]=Math.max(dv[k],Math.abs(f.volume_ml[k]-mix(a.volume_ml[k],z.volume_ml[k])));dq[k]=Math.max(dq[k],Math.abs(f.flow_L_s[k]-mix(a.flow_L_s[k],z.flow_L_s[k])));dm[k]=Math.max(dm[k],Math.abs(f.mapped_fraction[k]-mix(a.mapped_fraction[k],z.mapped_fraction[k])));}
   dp=Math.max(dp,Math.abs(f.pressure_trachea_Pa-mix(a.pressure_trachea_Pa,z.pressure_trachea_Pa)));
  }
  const metrics={};for(const [i,l] of lobes.entries()){const ref=b.lobes[l].reference_gas_volume_ml,peak=Math.max(ref/1000/b.period_s*.01,...fine.map(f=>Math.abs(f.flow_L_s[i])));metrics[l]={max_volume_difference_ml:dv[i],volume_reference_fraction:dv[i]/ref,max_flow_difference_L_s:dq[i],flow_peak_fraction:dq[i]/peak,mapped_volume_fraction:dm[i]};}
  const pressure=dp/Math.max(1,Math.abs(b.airway_opening_pressure_Pa),b.pleural_pressure_swing_Pa),state=pressure<=limits.tracheal_pressure_scale_fraction&&Object.values(metrics).every(m=>["volume_reference_fraction","flow_peak_fraction","mapped_volume_fraction"].every(k=>m[k]<=limits[k]))?"WITHIN_DESCRIPTIVE_TOLERANCE":"TIME_GRID_REVIEW_REQUIRED";
  return {sample_count:coarse.length,lobes:metrics,max_tracheal_pressure_difference_Pa:dp,tracheal_pressure_scale_fraction:pressure,state};
 }
 function validate(d){const e=d.temporal_audit,p=d.parameters,b=p.mechanics,n=b.steps_per_cycle,other=alternateSteps(p);
  require(e?.profile==="AR13-14/1"&&e.lobes_mask_sha256===d.lobes_mask_sha256&&e.primary_solution_replaced===false&&e.clinical_validation===false&&e.primary_steps_per_cycle===n&&e.alternate_steps_per_cycle===other&&e.simulated_cycles===b.cycles&&e.period_s===b.period_s&&same(limits,e.thresholds));
  const primary=primaryFrames(d),pb=balance(primary,p,n);require(same(pb,e.primary_balance)&&lobes.every(l=>["inspired_ml","expired_ml"].every(k=>close(pb[k][l],d.last_cycle.summary[l][k],1e-6))));
  if(e.state==="ALTERNATE_RUN_UNAVAILABLE"){require(e.reason==="ALTERNATE_SOLVER_REJECTED"&&["alternate_frames","alternate_balance","comparison"].every(k=>!Object.hasOwn(e,k)));return true;}
  const alternate=e.alternate_frames,ab=balance(alternate,p,other),result=comparison(primary,alternate,p);require(e.state===result.state&&same(ab,e.alternate_balance)&&same(result,e.comparison));return true;
 }
 return {alternateSteps,balance,comparison,validate};
});
