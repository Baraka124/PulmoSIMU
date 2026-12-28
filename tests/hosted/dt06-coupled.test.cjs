const {test}=require('node:test'),assert=require('node:assert/strict');
test('DT06 storage inversion and bounds',async()=>{
 const {makeBed}=await import('../../experimental/anatomy/dt06-coupled.mjs');
 const bed=makeBed(2317,8);
 PulmoDTAnatomy.W.forEach((w,j)=>{
  const s=bed.state(j,70*w);
  assert.ok(Math.abs(s.pressure-10.5)<1e-8&&Math.abs(s.response-1)<1e-8);
  assert.ok(bed.state(j,71*w).pressure>s.pressure);
  assert.throws(()=>bed.state(j,0),/storage/);
 });
 assert.throws(()=>PulmoDTPhysiology.simulate(PulmoDTPhysiology.defaults(),PulmoDTAnatomy.build({...PulmoDTAnatomy.defaults(),seed:2}),{pressureBed:bed}),/Incompatible/);
});
test('DT06 coupled replay preserves species and volume, retains raw stress',async()=>{
 const {ensemble}=await import('../../experimental/anatomy/dt06-coupled.mjs');
 const x=ensemble(),ref=require('../../experimental/DT06_3_EVIDENCE.json')[0];
 for(const [i,r] of x.runs.entries()){
  assert.ok(r.audit.min_blood_volume_ml>0&&r.audit.min_air_species_ml>0);
  for(const k of Object.keys(x.raw_delta))assert.ok(Math.abs(r.summary[k]-ref.runs[i].summary[k])<1e-6);
 }
 assert.ok(Math.abs(x.raw_delta.mean_PA_mmHg)>1);
});
