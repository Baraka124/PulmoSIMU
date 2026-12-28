const {test}=require('node:test'),assert=require('node:assert/strict');
test('DT06 paired isolation and conservative component solves',async()=>{
 const {candidate}=await import('../../experimental/anatomy/dt06-corrected.mjs');
 const A=PulmoDTAnatomy,a=A.build({...A.defaults(),grid:4}),p={...PulmoDTPhysiology.defaults(),warmup_breaths:4};
 const predict=candidate(),run=raw=>predict(p,a,{structuralScenario:true,raw});
 const c=run(false),r=run(true);
 const total=structuralScenario=>A.coefficients(a,{structuralScenario}).reduce((s,l)=>s+l.hydraulic_conductance_factor,0);
 assert.ok(Math.abs(total(true)*c.scale-total(false))<1e-12);
 assert.equal(r.scale,1);
 assert.ok(c.summary.mean_PA_mmHg>r.summary.mean_PA_mmHg);
 for(const x of [c,r])for(const audit of [x.audit,x.coarseAudit])assert.ok(audit.max_blood_volume_residual_ml<1e-6&&Math.max(...audit.max_species_residual_ml)<1e-6);
});
test('DT06 refinement across all seeds',()=>{
 const rows=require('../../experimental/DT06_6.json');
 assert.equal(rows.length,3);
 for(const r of rows){
  assert.deepEqual(r.steps,[.004,.002,.001,.0005]);
  for(const x of Object.values(r.metrics)){
   const [a,b,c]=x.changes.map(Math.abs);
   assert.ok(a>b&&b>c&&Math.abs(x.extrapolated_changes[1])<c);
  }
 }
});
test('DT06 recompute locked scores from paired rows',async()=>{
 for(const n of ['microcirculation','micro-fidelity','dt-anatomy','dt-physiology','dt-calibration','dt-longitudinal','dt-validation'])await import('../../experimental/anatomy/hosted-'+n+'.js');
 const e=require('../../experimental/DT06_7.json'),V=PulmoDTValidation;
 assert.equal(e.protocol,(await V.lock(V.makePlan())).protocol_sha256);
 assert.deepEqual(e.rules,V.defaultRules());
 assert.deepEqual(e.corrected.reference,e.unscaled.reference);
 assert.equal(e.rows.length,30);
 for(const c of [e.corrected,e.unscaled])for(const stress of [false,true])for(const rule of e.rules){
  const errors=e.rows.flatMap((r,i)=>{
   if(r.key!==rule.key)return [];
   const ref=c.reference[i];
   for(const k of ['key','case_id','day'])assert.equal(ref[k],r[k]);
   assert.ok(Number.isFinite(r.value));
   return [r.value-ref.value-(stress?c.diagnostics[i].grid_delta:0)];
  });
  assert.equal(errors.length,6);
  const x=(stress?c.structural:c.endpoints).find(x=>x.key===rule.key);
  const bias=errors.reduce((a,b)=>a+b)/6,rmse=Math.sqrt(errors.reduce((a,b)=>a+b*b,0)/6);
  assert.ok(Math.abs(x.bias-bias)<1e-8&&Math.abs(x.rmse-rmse)<1e-8);
  assert.equal(x.status==='CRITERIA_MET',rmse<=rule.max_RMSE&&Math.abs(bias)<=rule.max_abs_bias&&errors.filter(v=>Math.abs(v)<=rule.absolute_tolerance).length/6>=rule.min_inside_fraction);
 }
});
