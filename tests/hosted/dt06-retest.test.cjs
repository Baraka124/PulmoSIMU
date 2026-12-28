const {test}=require('node:test'),assert=require('node:assert/strict');
test('DT06 candidate refinement conserves blood and species and reproduces fine corner',async()=>{
 const {makeBed}=await import('../../experimental/anatomy/dt06-coupled.mjs');
 const rows=require('../../experimental/DT06_4_REFINEMENT.json');
 assert.equal(new Set(rows.map(x=>[x.spacing,x.step_s].join('/'))).size,9);
 for(const x of rows)assert.ok(x.audit.max_blood_volume_residual_ml<1e-6&&Math.max(...x.audit.max_species_residual_ml)<1e-6);
 const p=PulmoDTPhysiology.defaults(),a=PulmoDTAnatomy.build();
 assert.throws(()=>PulmoDTPhysiology.simulate(p,a,{step_s:.001}),/Unsupported/);
 const r=PulmoDTPhysiology.simulate(p,a,{step_s:.001,pressureBed:makeBed(2317,8,.5)});
 for(const k of Object.keys(r.cycle_drift))assert.ok(Math.abs(r.summary[k]-rows.at(-1).summary[k])<1e-6);
});
test('DT06 locked coverage and unchanged endpoint decisions',async()=>{
 for(const n of ['microcirculation','micro-fidelity','dt-anatomy','dt-physiology','dt-calibration','dt-longitudinal','dt-validation'])await import('../../experimental/anatomy/hosted-'+n+'.js');
 const e=require('../../experimental/DT06_4_EVIDENCE.json');
 assert.deepEqual(e.rules,PulmoDTValidation.defaultRules());
 assert.equal(e.protocol,(await PulmoDTValidation.lock(PulmoDTValidation.makePlan())).protocol_sha256);
 assert.equal(e.rows.length,30);
 assert.ok(e.rows.every(r=>Number.isFinite(r.value)));
 for(const c of [e.matched,e.legacyComparator])for(const list of [c.endpoints,c.structural]){
  assert.equal(list.length,5);
  for(const x of list){
   const rule=e.rules.find(r=>r.key===x.key);
   assert.equal(x.paired,6);
   assert.equal(x.case_count,3);
   assert.equal(x.status==='CRITERIA_MET',x.rmse<=rule.max_RMSE&&Math.abs(x.bias)<=rule.max_abs_bias&&x.within_tolerance_fraction>=rule.min_inside_fraction);
  }
 }
});
