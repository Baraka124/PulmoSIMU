const {test}=require("node:test"),assert=require("node:assert/strict");
let api;
test.before(async()=>{const mod=await import("../../experimental/anatomy/hosted-cardiopulmonary.js");api=globalThis.PulmoHostedCardiopulmonary||mod.default;});
function fixture(){
 const groups=["LUL","LLL","RUL","RML","RLL"],ct="a".repeat(64),parent={name:"coupled-respiration-experiment.json",group:"b".repeat(64),sha256:"c".repeat(64)},asset={name:"cardiopulmonary-experiment.json",group:"d".repeat(64),sha256:"e".repeat(64),bytes:500};
 const pub={schema:"pulmo.hosted-publication/1",experiment_id:asset.group,request:{mode:"cardiopulmonary",review_attested:true,parent_sha256:parent.sha256,parent_experiment_id:parent.group},assets:{[asset.name]:{sha256:asset.sha256,bytes:500}}};
 const row={fresh_ventilation_source_L_min:1,mean_perfusion_L_min:1,V_Q_source:1,alveolar_PO2_mmHg:80,alveolar_PCO2_mmHg:40,O2_uptake_ml_min:40,CO2_release_ml_min:40};
 const data={schema:"pulmo.cardiopulmonary-experiment/1",ct_sha256:ct,parent_manifest_sha256:parent.sha256,review:"PENDING",clinical_navigation_allowed:false,lobes:groups,results:{frames:Array.from({length:41},(_,i)=>({time_s:i/10,regional_perfusion_L_min:[1,1,1,1,1],pulmonary_flow_L_min:5})),lobes:Object.fromEntries(groups.map(l=>[l,{...row}])),totals:{mean_pulmonary_flow_L_min:5,oxygen_delivery_proxy_ml_min:900,O2_uptake_ml_min:200,CO2_release_ml_min:200,equivalent_arterial_saturation_fraction:.95}}};
 return {data,pub,asset,parent,ct};
}
const validate=(f)=>api.validate(f.data,f.pub,f.asset,[f.parent,f.asset],f.ct);
test("requires explicit research template",()=>{const p=api.template();assert.equal(p.operator_parameters_attested,false);assert.equal(p.parameter_source,"ASSUMED_RESEARCH");assert.equal(p.hemoglobin_g_dL,null);assert.equal(Object.keys(p.lobes).length,5);});
test("parent and publication must match",()=>{const f=fixture();assert.equal(validate(f),f.parent);f.pub.request.parent_sha256="wrong";assert.throws(()=>validate(f),/identity/);});
test("rejects foreign source CT, parent group, and invalid clinical flag",()=>{let f=fixture();f.ct="x";assert.throws(()=>validate(f));f=fixture();f.parent.group="other";assert.throws(()=>validate(f),/parent/);f=fixture();f.data.clinical_navigation_allowed=true;assert.throws(()=>validate(f));});
test("rejects malformed or nonconservative perfusion frames",()=>{let f=fixture();f.data.results.frames[12].pulmonary_flow_L_min=6;assert.throws(()=>validate(f),/trace/);f=fixture();f.data.results.frames[12].time_s=-1;assert.throws(()=>validate(f),/trace/);});
