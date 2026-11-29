import test from 'node:test';
import assert from 'node:assert/strict';
import '../anatomy/local-airway-physiology.js';
const P=globalThis.PulmoLocalAirwayPhysiology;
function tube(flip=false){
 const dims=[32,32,24],s=flip?-1:1,affine=[[s,0,0,flip?31:0],[0,1,0,0],[0,0,2,0],[0,0,0,1]];
 const mask=new Uint8Array(32*32*24),nodes=[],edges=[];
 for(let z=2;z<22;z++){
  for(let y=0;y<32;y++)for(let x=0;x<32;x++)if((x-16)**2+(y-16)**2<=16)mask[x+32*(y+32*z)]=1;
  const id=nodes.length;nodes.push({id,centroid_RAS_mm:[s*16+(flip?31:0),16,2*z],area_mm2:49});if(id)edges.push({source:id-1,target:id});
 }
 return {volume:{dims,affine},airway:{mask,nodes,edges}};
}
test('orthogonal native-mask sections preserve physical length, area and affine reflection',()=>{
 for(const flip of [false,true]){
  const {volume,airway}=tube(flip),g=P.build(volume,airway),b=g.branches[0];
  assert.equal(g.status,'CANDIDATE');assert.equal(g.branches.length,1);assert.equal(b.path_node_ids.length,20);
  assert.equal(b.length_mm,38);assert.equal(b.tortuosity,1);assert.ok(b.eligible);
  assert.ok(b.sections.every(s=>s.status==='ESTIMATED'&&Math.abs(s.area_mm2-49)<3));
  assert.ok(b.sections.every(s=>Math.abs(s.normal_RAS[2])===1));
 }
});
function graph(){
 const branch=(id,start,end)=>({id,start,end,eligible:true,length_mm:10,sections:[{status:'ESTIMATED',arc_mm:2,area_mm2:Math.PI*4},{status:'ESTIMATED',arc_mm:8,area_mm2:Math.PI*4}]});
 return {status:'CANDIDATE',branches:[branch(0,0,1),branch(1,1,2),branch(2,1,3)]};
}
const config={branch_ids:[0,1,2],root_id:0,inlet_Pa:1,outlet_Pa:0,viscosity_Pa_s:1.8e-5,density_kg_m3:1.2,attested:true};
test('bifurcating network agrees with analytic series/parallel result in SI units',()=>{
 const r=P.solve(graph(),config),R=8*config.viscosity_Pa_s*.01/(Math.PI*.002**4),Q=1/(1.5*R);
 assert.ok(Math.abs(r.branches[0].resistance_Pa_s_m3/R-1)<1e-12);
 assert.ok(Math.abs(r.quality.inlet_flow_m3_s/Q-1)<1e-12);
 assert.ok(Math.abs(r.nodes.find(n=>n.id===1).pressure_Pa-1/3)<1e-12);
 assert.ok(Math.abs(r.branches[1].flow_m3_s-Q/2)<1e-12);
 assert.ok(r.quality.max_internal_mass_balance_m3_s<1e-12);
 assert.ok(Math.abs(r.quality.power_residual_W)<1e-12);
});
test('missing review, disconnected subsets and ineligible branches are rejected',()=>{
 assert.throws(()=>P.solve(graph(),{...config,attested:false}),/reviewed/);
 assert.throws(()=>P.solve(graph(),{...config,root_id:1}),/terminal/);
 const g=graph();g.branches[0].eligible=false;assert.throws(()=>P.solve(g,config),/measured sections/);
 const h=graph();h.branches[2].start=4;assert.throws(()=>P.solve(h,{...config,branch_ids:[0,2]}),/connected/);
 assert.equal(P.build({}, {nodes:[],edges:[]}).status,'UNRESOLVED');
});
