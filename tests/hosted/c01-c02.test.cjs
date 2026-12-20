const {test,before}=require("node:test"),assert=require("node:assert/strict"),{fixture}=require("./ll-multiscale-fixture.cjs");let ms,reg,fidelity;
before(async()=>{for(const n of ["multiscale","anatomy-registry","fidelity"])await import("../../experimental/anatomy/hosted-"+n+".js");ms=globalThis.PulmoMultiscale;reg=globalThis.PulmoAnatomyRegistry;fidelity=globalThis.PulmoAnatomyFidelity;});
test("optional evidence identity, ordering, duplicates and asset IDs invalidate cache correctly",()=>{
 const f=fixture(),key=(inv=f.inventory)=>reg.inventoryKey(f.caseId,f.ct,inv),base=key();
 assert.equal(key([...f.inventory].reverse()),base);
 for(const name of ["atlas/territories.json","atlas/vascular.json"]){
  const a=f.inventory.find(x=>x.name===name);assert.notEqual(key(f.inventory.map(x=>x===a?{...x,sha256:"f".repeat(64)}:x)),base);
  assert.notEqual(key(f.inventory.map(x=>x===a?{...x,asset_id:"f".repeat(64)}:x)),base);
  assert.notEqual(key([...f.inventory,a]),base);
 }
});
test("duplicate coordinates, nonlocal edges and false branch closure fail closed per network",()=>{
 for(const bad of [g=>{g.nodes_ijk[4]=g.nodes_ijk[3].slice();g.nodes_ras_mm[4]=g.nodes_ras_mm[3].slice();},g=>{g.nodes_ijk[4]=[15,3,3];g.nodes_ras_mm[4]=[15,3,3];},g=>{g.branches[0].closed=true;}]){
  const f=fixture();bad(f.graph.networks.airway);const m=ms.contract(f);assert.equal(m.networks.airway,undefined);assert.ok(m.networks.artery);assert.match(m.errors.join(" "),/Duplicate native graph node|nonadjacent|closure/);
 }
});
test("components, length, seam count, disconnected proximity and bounded comparison",()=>{
 const f=fixture(),g=f.graph.networks.airway;g.nodes_ijk[3]=[6,3,2];g.nodes_ras_mm[3]=[6,3,2];g.nodes_ijk[4]=[7,3,2];g.nodes_ras_mm[4]=[7,3,2];g.node_lobes[3]=g.node_lobes[4]=1;g.seam_nodes[3]=false;g.branches[1].seam_contact=false;g.graph_components=1;
 const m=ms.contract(f),a=m.networks.airway,t=fidelity.topology(a);
 assert.equal(t.summary.components,2);assert.equal(t.summary.total_length_mm,3);assert.equal(t.summary.largest_length_fraction,2/3);assert.deepEqual(t.summary.published_summary_mismatches,["graph_components"]);assert.equal(t.componentOf[4],3);
 const p=fidelity.endpointProximity(a,t);assert.equal(p.rows[0].distance_mm,2);assert.equal(p.rows[0].relation,"DISCONNECTED_PROXIMITY_ONLY");assert.equal(p.rows[0].component_a,0);assert.equal(p.rows[0].component_b,3);
 a.seam_nodes[3]=true;assert.ok(fidelity.endpointProximity(a,t).rows.every(x=>x.node_a!==3&&x.node_b!==3));assert.equal(fidelity.endpointProximity(a,t,{pairBudget:0}).partial,true);
});
test("source surface audit is bound to quality, mask label, source count and native metadata",()=>{
 const f=fixture();function add(name,i){const a={name,group:"anatomy",bytes:1000,sha256:i.toString(16).padStart(64,"0"),asset_id:(i+100).toString(16).padStart(64,"0")};f.inventory.push(a);f.atlas.assets[name]={sha256:a.sha256,bytes:a.bytes};return a;}
 const q=add("atlas/surfaces/quality.json",20),native=add("atlas/surfaces/atlas.glb",21);f.atlas.stages={"R4.6":{layers:{LUL:{state:"SURFACE_REVIEW_PENDING"}}}};
 const quality={schema:"pulmo.atlas-surfaces/1",ct_sha256:f.ct,clinical_navigation_allowed:false,glb:"atlas.glb",glb_units:"m",layers:{LUL:{source_mask_sha256:f.atlas.sources.lobes.sha256,source_label:1,source_voxels:100,state:"SURFACE_REVIEW_PENDING",faces:80,source_boundary_contact:true}}};
 const m=ms.contract(f),report=fidelity.surfaceRows(m,quality,f.atlas,f.inventory);assert.equal(report.rows[0].faces,80);assert.equal(report.rows[0].volume_ml,.1);assert.equal(report.rows[0].acquisition_contact,true);assert.ok(report.required.includes(q)&&report.required.includes(native));
 assert.equal(report.rows[1].state,"UNRESOLVED_SOURCE");quality.layers.LUL.source_voxels=90;assert.equal(fidelity.surfaceRows(m,quality,f.atlas,f.inventory).rows[0].state,"SOURCE_COUNT_MISMATCH");
 quality.ct_sha256="b".repeat(64);assert.throws(()=>fidelity.surfaceRows(m,quality,f.atlas,f.inventory),/identity/);
});
test("render-only lobar normal filtering is bounded, reversible, and never modifies topology or network normals",()=>{
 const x={name:"LUL",pos:new Float32Array([0,0,0,.001,0,0,0,.001,0]),nor:new Float32Array([0,0,1,.5,0,Math.sqrt(.75),0,.5,Math.sqrt(.75)]),idx:new Uint32Array([0,1,2])},initial={pos:x.pos.slice(),nor:x.nor.slice(),idx:x.idx.slice()},r=fidelity.softNormals(x);
 assert.ok(r.audit.changed>0);assert.ok(r.audit.max_angle_deg<=20.01);assert.deepEqual(x.pos,initial.pos);assert.deepEqual(x.nor,initial.nor);assert.deepEqual(x.idx,initial.idx);assert.notDeepEqual(r.normals,initial.nor);assert.equal(fidelity.softNormals({...x,name:"airway"}),null);
});
