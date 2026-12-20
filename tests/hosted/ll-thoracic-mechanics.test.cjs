const test=require("node:test"),assert=require("node:assert/strict");
const load=async()=>{await import("../../experimental/anatomy/hosted-thoracic-mechanics.js");return globalThis.PulmoThoracicMechanics;};
const close=(a,b,tol=1e-9)=>assert.ok(Math.abs(a-b)<=tol, a+" != "+b);
test("LL.2.1 bilateral model defaults conserve gas and blood, satisfy valves and force constraints, refine on both grids",async()=>{
 const api=await load(),p=api.defaults(),r=api.experiment(p);
 assert.equal(r.source_geometry,null);assert.equal(r.clinical_validation,false);assert.equal(r.classification,"MODELED_ASSUMED_RESEARCH");
 assert.equal(r.primary.frames.length,241);assert.equal(r.primary.frames[0].elapsed_s,0);close(r.primary.frames.at(-1).elapsed_s,8);
 for(const a of [r.primary.audit,r.coarse_audit,r.control.audit,r.control_coarse_audit]){
  assert.equal(a.state,"PASS");assert.ok(a.max_air_balance_L<1e-8);assert.ok(a.max_blood_drift_ml<1e-6);assert.ok(a.max_tracheal_pressure_residual_cmH2O<1e-9);assert.ok(a.max_airway_pressure_residual_cmH2O<1e-9);assert.equal(a.max_hard_stop_violation_cm,0);assert.equal(a.max_stop_sign_violation,0);assert.ok(a.min_valve_flow_ml_s>=0&&a.min_contact_pressure_cmH2O>=0);
 }
 assert.equal(r.refinement.state,"WITHIN_NUMERICAL_GUARD");assert.equal(r.control_refinement.state,"WITHIN_NUMERICAL_GUARD");
 for(const f of r.primary.frames){assert.ok(f.gas_L>0);close(f.cardiac.volume_ml.reduce((a,b)=>a+b,0),r.primary.audit.initial_total_blood_ml,1e-6);for(const [i,s] of f.sides.entries()){const q=p[api.SIDES[i]];assert.ok(s.diaphragm_cm>=q.diaphragm_min_cm&&s.diaphragm_cm<=q.diaphragm_max_cm);assert.ok(s.wall_cm>=q.wall_min_cm&&s.wall_cm<=q.wall_max_cm);close(s.contact_cmH2O,q.contact_elastance*Math.max(0,-s.gap_L));}for(const j of [0,2,3,5])assert.ok(f.cardiac.flow_ml_s[j]>=0);}
 assert.ok(r.summary.gas_range_L.max>r.summary.gas_range_L.min);
 assert.notEqual(r.summary.pulmonary_flow_mean_L_min,r.control_summary.pulmonary_flow_mean_L_min);
 assert.deepEqual(p,api.defaults(),"input parameters must not mutate");
});
test("LL.2.1 reciprocal coupling is causal in both directions, and zero truly decouples models",async()=>{
 const api=await load(),p=api.defaults(),base={gas:[2,2],d:[0,0],w:[0,0],blood:p.circulation.initial_volume_ml.slice()},x=structuredClone(base);
 x.blood[0]+=100;x.blood[5]-=100;
 const a=api.instant(0,base,p),b=api.instant(0,x,p);
 assert.ok(b.sides[0].pleural_cmH2O>a.sides[0].pleural_cmH2O);assert.ok(b.sides[1].pleural_cmH2O>a.sides[1].pleural_cmH2O);assert.ok(b.bulk_airflow_L_s<a.bulk_airflow_L_s);
 const y=structuredClone(base);y.d[0]=1;y.d[1]=1;const c=api.instant(0,y,p);
 assert.ok(c.cardiac.external_mmHg<a.cardiac.external_mmHg);assert.ok(c.cardiac.venous_return_ml_s>a.cardiac.venous_return_ml_s);
 const off={...p,cardiac_coupling:0},o=api.instant(0,base,off),ob=api.instant(0,x,off),oc=api.instant(0,y,off);
 assert.equal(o.sides[0].pleural_cmH2O,ob.sides[0].pleural_cmH2O);assert.deepEqual(o.cardiac.pressure_mmHg,oc.cardiac.pressure_mmHg);assert.equal(oc.cardiac.external_mmHg,0);
 const r=api.experiment(off);assert.deepEqual(r.primary,r.control);assert.ok(r.primary.frames.some(f=>f.cardiac.aortic_flow_ml_s>0));
});
test("LL.2.1 unilateral contact and constrained diaphragm stop actually activate in restricted travel scenario",async()=>{
 const api=await load(),p=api.defaults();for(const s of api.SIDES){p[s].diaphragm_max_cm=.65;p[s].wall_max_cm=.15;p[s].clearance_L=.01;}
 const r=api.experiment(p);assert.ok(r.primary.audit.stop_steps>0);assert.ok(r.primary.audit.contact_steps>0);assert.ok(r.primary.audit.max_packing_compression_L>0);assert.equal(r.primary.audit.max_hard_stop_violation_cm,0);assert.equal(r.refinement.state,"WITHIN_NUMERICAL_GUARD");
 assert.ok(r.primary.frames.some(f=>f.sides.some(s=>s.diaphragm_cm===.65&&s.diaphragm_reaction<0)));assert.ok(r.primary.frames.some(f=>f.sides.some(s=>s.contact_cmH2O>0)));
 const hi=api.constrainedStep(.9,10,1,0,1,.1),lo=api.constrainedStep(.1,-10,1,0,1,.1);assert.equal(hi.next,1);assert.ok(hi.reaction<0);assert.equal(lo.next,0);assert.ok(lo.reaction>0);close(hi.balance,0);
});
test("LL.2.1 asymmetric diaphragm drive has side-specific effect and invalid inputs are rejected",async()=>{
 const api=await load(),p=api.defaults();p.right.diaphragm_drive=1.5;const r=api.experiment(p);
 assert.ok(r.summary.sides[0].diaphragm_range_cm.max>r.summary.sides[1].diaphragm_range_cm.max+.5);
 const bad=api.defaults();bad.right.diaphragm_max_cm=-1;assert.throws(()=>api.experiment(bad));const b=api.defaults();b.cardiac_coupling=Infinity;assert.throws(()=>api.validate(b));const fake=api.defaults();fake.parameter_source="CT_MEASURED";assert.throws(()=>api.validate(fake));
});
