const test=require("node:test"),assert=require("node:assert/strict"),F=require("../../experimental/xr/hosted-fields.js");
const h=c=>c.repeat(64),id=h("a");
function fixture(){
 const asset={group:id,name:"field-review.json",sha256:h("b"),bytes:20},solver={group:id,name:"stokes-fields.npz",sha256:h("c"),bytes:50},receipt={group:"anatomy",name:"anatomy-receipt.json",sha256:h("d"),bytes:80},parent={group:"anatomy",name:"domain/domain.json",sha256:h("e"),bytes:90},pub={group:id,name:"publication.json",sha256:h("f"),bytes:100};
 const inventory=[asset,solver,receipt,parent,pub];
 const sample=(quantity,unit,values)=>({quantity,unit,location:"nodes",time_s:null,positions_RAS_mm:[[1,2,3],[4,5,6]],values,range:[Math.min(...values),Math.max(...values)],sample_count:2});
 const data={schema:"pulmo.hosted-field-review/1",mode:"fluid_fem",review:"PENDING",clinical_navigation_allowed:false,coordinate_units:"mm",source_asset:solver.name,source_sha256:solver.sha256,fields:[sample("Pressure","Pa",[-2,5]),sample("Speed","m/s",[0,.4])]};
 const publication={schema:"pulmo.hosted-publication/1",experiment_id:id,request:{schema:"pulmo.hosted-experiment-request/1",mode:data.mode,review_attested:true,anatomy_receipt_sha256:receipt.sha256,parent_sha256:parent.sha256,parent_experiment_id:null},assets:{[asset.name]:{sha256:asset.sha256,bytes:asset.bytes},[solver.name]:{sha256:solver.sha256,bytes:solver.bytes}}};
 return {asset,solver,receipt,parent,pub,inventory,data,publication};
}
test("valid numerical samples and verified lineage stay nonclinical and overlay blocked",()=>{const f=fixture(),v=F.validate(f.data,f.asset,f.inventory),r=F.lineage(v,f.publication,f.inventory);assert.equal(r.lineageVerified,true);assert.equal(r.spatialOverlayAllowed,false);assert.equal(r.clinicalValidated,false);assert.equal(r.fields[0].values[0],-2);assert.throws(()=>F.mapSamples(r,0,null));});
test("reject fabricated range, invalid unit, and negative speed",()=>{for(const modify of [d=>d.fields[0].range=[-3,5],d=>d.fields[0].unit="mm",d=>{d.fields[1].values[0]=-1;d.fields[1].range[0]=-1;}]){const f=fixture();modify(f.data);assert.throws(()=>F.validate(f.data,f.asset,f.inventory));}});
test("reject missing or mismatched solver artifact",()=>{const f=fixture();assert.throws(()=>F.validate(f.data,f.asset,f.inventory.filter(x=>x!==f.solver)));f.data.source_sha256=h("0");assert.throws(()=>F.validate(f.data,f.asset,f.inventory));});
test("reject stale anatomy, wrong experiment, wrong parent, and publication byte mismatch",()=>{for(const modify of [p=>p.request.anatomy_receipt_sha256=h("0"),p=>p.experiment_id=h("0"),p=>p.request.parent_sha256=h("0"),p=>p.assets["field-review.json"].bytes++]){const f=fixture(),v=F.validate(f.data,f.asset,f.inventory);modify(f.publication);assert.throws(()=>F.lineage(v,f.publication,f.inventory));}});
test("reject absent publication or duplicated parent",()=>{const f=fixture(),v=F.validate(f.data,f.asset,f.inventory);assert.throws(()=>F.lineage(v,f.publication,f.inventory.filter(x=>x!==f.pub)));assert.throws(()=>F.lineage(v,f.publication,[...f.inventory,f.parent]));});

function temporalFixture(){
 const f=fixture();f.data.mode="transient_fem";f.solver.name="transient-fem-fields.npz";f.data.source_asset=f.solver.name;
 for(const field of f.data.fields)field.time_s=2;
 f.data.temporal={schema:"pulmo.hosted-field-time/1",solved_count:5,indices:[0,2,4],times_s:[0,1,2],pressure_Pa:[[0,1],[-3,7],[-2,5]],speed_m_s:[[0,0],[.2,.8],[0,.4]],interpolation:false};return f;
}
test("exact retained time snapshots preserve global ranges and final samples",()=>{const f=temporalFixture(),v=F.validate(f.data,f.asset,f.inventory);assert.equal(v.temporal.solvedCount,5);assert.equal(v.temporal.times[1],1);assert.equal(v.temporal.series[0].range[0],-3);assert.equal(v.temporal.series[0].range[1],7);assert.equal(v.temporal.series[1].range[1],.8);assert.equal(v.temporal.interpolation,false);});
test("reject interpolated, reordered, inconsistent or nonfinite snapshots",()=>{for(const modify of [t=>t.interpolation=true,t=>t.times_s[1]=3,t=>t.pressure_Pa[2][0]=42,t=>t.speed_m_s[1][0]=-1,t=>t.indices[0]=1,t=>t.pressure_Pa[1][0]=Infinity]){const f=temporalFixture();modify(f.data.temporal);assert.throws(()=>F.validate(f.data,f.asset,f.inventory));}});
test("older transient publications remain final-state only",()=>{const f=temporalFixture();delete f.data.temporal;assert.equal(F.validate(f.data,f.asset,f.inventory).temporal,null);});
