const {test,before}=require("node:test"),assert=require("node:assert/strict");
let D;
before(async()=>{D=await import("../../experimental/anatomy/dt06-structure.mjs");});
const near=(a,b,t=1e-10)=>assert.ok(Math.abs(a-b)<t*Math.max(Math.abs(a),Math.abs(b),1e-12),a+" != "+b);
test("DT.06.1 frozen network matches analytic series and parallel laws",()=>{
  const graph=(edges,n)=>({nodes:Array.from({length:n},()=>({})),inlet:0,outlet:n-1,edges:edges.map(([a,b],id)=>({a,b,id,kind:"capillary"}))});
  near(D.frozenAudit(graph([[0,1],[1,2]],3),[2,3]).conductance,1/5);
  near(D.frozenAudit(graph([[0,1],[0,1]],2),[2,3]).conductance,1/2+1/3);
  assert.throws(()=>D.frozenAudit(graph([[0,1]],2),[-1]),/Invalid/);
});
test("DT.06.1 Shapley additive, symmetric interaction and null factor",()=>{
  assert.deepEqual(D.shapley([0,2,3,5],2),[2,3]);
  assert.deepEqual(D.shapley([0,0,0,4],2),[2,2]);
  assert.deepEqual(D.shapley([0,3,0,3],2),[3,0]);
});
test("DT.06.1 reproduce previously locked ratios and close all lobar and aggregate accounts",()=>{
  const expected=[1.48246,1.53598,1.43805];
  for(const [i,seed] of D.canonicalSeeds.entries()){
    const x=D.diagnose(seed);
    near(x.hydraulic_ratio_4_over_8,expected[i],1e-5);
    assert.equal(x.physical_coefficients_invariant,true);
    assert.equal(x.lobes.length,5);
    for(const l of [x,...x.lobes]){
      const {total,...terms}=l.hydraulic_log_attribution;
      near(Object.values(terms).reduce((a,b)=>a+b,0),total);
      near(Math.exp(total),l.hydraulic_ratio_4_over_8,2e-6);
    }
    for(const l of x.lobes){
      near(Math.exp(Object.values(l.membrane_log_ratio_terms).reduce((a,b)=>a+b,0)),l.membrane_ratio_4_over_8);
      assert.equal(l.grid4.assumed_capillary_blood_ml,l.grid8.assumed_capillary_blood_ml);
      assert.ok(l.max_frozen_node_residual<1e-8&&l.max_frozen_mass_residual<1e-8&&l.max_frozen_power_residual<1e-8);
      for(const g of [l.grid4,l.grid8])near(Object.values(g.class_power_fraction).reduce((a,b)=>a+b,0),1,1e-8);
    }
  }
  assert.throws(()=>D.diagnose(0),/Invalid seed/);
});
test("DT.06.1 sensitivity cases and committed evidence reproduce within floating point tolerance",()=>{
  const stored=JSON.parse(require("node:fs").readFileSync(require("node:path").join(__dirname,"../../experimental/DT06_1_EVIDENCE.json"),"utf8"));
  const actual=D.evidence();
  function compare(a,b){
    if(typeof a==="number"){assert.ok(Math.abs(a-b)<=1e-8*Math.max(Math.abs(a),Math.abs(b),1e-9),a+" != "+b);return;}
    if(a&&typeof a==="object"){assert.deepEqual(Object.keys(a),Object.keys(b));for(const k of Object.keys(a))compare(a[k],b[k]);return;}
    assert.equal(a,b);
  }
  // Conservation residuals are audited directly, not compared to platform-specific roundoff.
  const clean=x=>JSON.parse(JSON.stringify(x,(k,v)=>/residual$|native_frozen_relative_error$/.test(k)?undefined:v));
  compare(clean(actual),clean(stored));
  assert.equal(actual.results.length,9);
  for(const x of actual.results)for(const l of x.lobes){
    assert.ok(l.hydraulic_ratio_4_over_8>1);
    assert.ok(l.max_frozen_node_residual<1e-8&&l.max_frozen_mass_residual<1e-8&&l.max_frozen_power_residual<1e-8);
  }
});
