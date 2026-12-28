const {test,before}=require('node:test'),assert=require('node:assert/strict');
let D;
before(async()=>{D=await import('../../experimental/anatomy/dt07-profile.mjs')});
test('unit conversion and named lobe mapping independent of order',()=>{
 const a=D.example();a.respiration.value=12;a.hemoglobin.value=135;a.oxygen.value=25;
 a.lobes[0].rest.value=700;a.lobes[4].vascular.value=3;
 const x=D.mapProfile(a);a.lobes.reverse();assert.deepEqual(D.mapProfile(a),x);
 assert.equal(x.physiology.period_s,5);assert.equal(x.physiology.Hb_g_dL,13.5);
 assert.equal(x.physiology.inspired_O2,.25);assert.equal(x.regional.volume_L[0],.7);
 assert.deepEqual(x.regional.vascular,[1,1,1,1,3]);
});
test('reject identifiers, invalid units, missing lobes and unsupported inputs',()=>{
 for(const edit of [a=>a.name='x',a=>a.origin='CLINICAL',a=>a.lobes.pop(),a=>a.lobes[1].lobe='RML',a=>a.oxygen.unit='fraction',a=>a.heart.value=NaN,a=>a.lobes[0].airway.value=7,a=>a.seed=0,a=>a.lobes[1].rest.value=0]){
 const a=D.example();edit(a);assert.throws(()=>D.mapProfile(a));
 }
});
test('observation roles and uncertainty stay separate from forward inputs',()=>{
 const a=D.example(),o={key:'mean_PA_mmHg',measurement:{value:22,unit:'mmHg'},sd:{value:1,unit:'mmHg'},role:'holdout'};
 a.observations.push(o);const x=D.mapProfile(a);
 o.measurement.value=24;const y=D.mapProfile(a);
 assert.equal(x.observations[0].value,22);assert.deepEqual({...x,observations:[]},{...y,observations:[]});
 a.observations.push(o);assert.throws(()=>D.mapProfile(a));a.observations.pop();o.sd.value=0;assert.throws(()=>D.mapProfile(a));
});
test('replay all five lobes with holdout and compare conserved solves',()=>{
 const run=D.profileRunner(),data=require('../../experimental/DT07_1_2.json');
 for(const {input,result} of data){
  const copy=structuredClone(input);
  copy.observations.push({key:'tidal_volume_L',measurement:{value:.4,unit:'L'},sd:{value:.02,unit:'L'},role:'holdout'});
  copy.lobes.reverse();
  const x=run(copy);
  for(const [i,l] of x.lobes.entries())for(const k of ['inspired_L_min','perfusion_L_min'])assert.ok(Math.abs(l[k]-result.lobes[i][k])<1e-6);
  for(const audit of [x.audit,x.coarseAudit])assert.ok(audit.max_blood_volume_residual_ml<1e-6&&Math.max(...audit.max_species_residual_ml)<1e-6);
 }
 assert.ok(data[1].result.lobes[3].inspired_L_min<data[0].result.lobes[3].inspired_L_min);
 assert.ok(data[2].result.lobes[1].perfusion_L_min<data[0].result.lobes[1].perfusion_L_min);
});
