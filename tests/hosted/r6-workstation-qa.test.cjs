const {test}=require('node:test');
const assert=require('node:assert/strict');
const fs=require('node:fs');
const vm=require('node:vm');
const source=fs.readFileSync('experimental/anatomy/hosted-workstation.js','utf8');
const segment=(a,b)=>source.slice(source.indexOf(a),source.indexOf(b));
function element(tag,text=''){
 return {tag,textContent:text,children:[],value:'',classList:{add(){},remove(){}},append(...x){this.children.push(...x)},prepend(...x){this.children.unshift(...x)},replaceChildren(...x){this.children=x},get firstChild(){return this.children[0]},setAttribute(){},hidden:false};
}
function env(){
 const nodes=Object.fromEntries(['parent','mode','parent-readiness','parameter-hint'].map(k=>[k,element(k)]));
 const c={assets:[],caps:{},selected:'case-a',record:{},$:k=>nodes[k],el:element,console};
 vm.createContext(c);vm.runInContext(segment('const respiratoryResults=','function render(){'),c);
 return {c,nodes};
}
const artifact=(name,group='anatomy')=>({name,group,asset_id:group+name});
test('regional and coupled parents selectable from immutable labels, missing mask diagnosed',()=>{
 const {c,nodes}=env();c.assets=['atlas/territories.json','atlas/quality.json','lung-model/lobes.nii.gz'].map(n=>artifact(n));
 nodes.mode.value='dynamic_respiration';c.parentOptions();assert.equal(nodes.parent.value,'anatomyatlas/territories.json');assert.equal(nodes.parent.disabled,false);assert.equal(nodes['parent-readiness'].hidden,true);
 nodes.mode.value='coupled_respiration';c.parentOptions();assert.equal(nodes.parent.disabled,false);
 c.assets=c.assets.filter(x=>x.name!=='lung-model/lobes.nii.gz');c.parentOptions();assert.equal(nodes.parent.disabled,true);const list=nodes['parent-readiness'].children.find(x=>x.tag==='ul');assert.deepEqual(list.children.map(x=>x.textContent),['lung-model/lobes.nii.gz']);
});
test('cardiopulmonary does not accept a regional result; job links stay in exact experiment group',()=>{
 const {c,nodes}=env();c.assets=[artifact('dynamic-respiration-experiment.json','job-a')];nodes.mode.value='cardiopulmonary';c.parentOptions();assert.equal(nodes.parent.disabled,true);
 c.assets.push(artifact('coupled-respiration-experiment.json','job-b'));c.parentOptions();assert.equal(nodes.parent.value,'job-bcoupled-respiration-experiment.json');
 assert.equal(c.resultForJob({experiment_id:'job-a',state:'RESULT_REVIEW_PENDING'}).group,'job-a');
 assert.equal(c.resultForJob({experiment_id:'job-b',state:'FAILED'}),null);
 assert.equal(c.resultForJob({experiment_id:'job-c',state:'RESULT_REVIEW_PENDING'}),undefined);
});
test('published result requires source identity, matching publication and active case',async()=>{
 const {c}=env();const a={...artifact('dynamic-respiration-experiment.json','job-a'),sha256:'res',bytes:42};
 const p=artifact('publication.json','job-a'),t={...artifact('atlas/territories.json'),sha256:'territories'};
 c.assets=[a,p,t];c.epoch=7;c.TextDecoder=TextDecoder;c.client={valid:()=>true,asset:async()=>new TextEncoder().encode(JSON.stringify({schema:'pulmo.hosted-publication/1',experiment_id:'job-a',request:{mode:'dynamic_respiration',review_attested:true,parent_sha256:'territories'},assets:{[a.name]:{sha256:'res',bytes:42}}}))};
 c.campusAccess={revalidate:async()=>true};
 const read=()=>c.respiratoryEvidence(a,{territories_sha256:'territories'},'case-a',7,[[t.name,t.sha256]]);
 assert.equal((await read()).length,3);c.epoch=8;assert.equal(await read(),null);c.epoch=7;c.campusAccess.revalidate=async()=>false;await assert.rejects(read,/authorization/);c.assets=[a,p];await assert.rejects(read,/unavailable/);
});

test('motion display assets must belong to exact result group and match five audited lobes',async()=>{
 await import('../../experimental/anatomy/hosted-coupled-respiration.js');
 const api=globalThis.PulmoHostedCoupledRespiration;
 const names=['LUL','LLL','RUL','RML','RLL'],matrix=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],mesh={name:'motion-display.glb',group:'job',bytes:123,sha256:'mesh'},quality={name:'motion-display-quality.json',group:'job',sha256:'quality',bytes:321};
 const d={ct_sha256:'ct',lobes_mask_sha256:'mask',display_surface_sha256:'mesh',display_quality_sha256:'quality',assets:{[mesh.name]:mesh,[quality.name]:quality},source_geometry:{model_from_ras_mm:matrix,ras_from_model:matrix,voxel_counts:Object.fromEntries(names.map(l=>[l,100]))}};
 assert.equal(api.displayArtifacts(d,[mesh,quality],'job').surface,mesh);
 assert.throws(()=>api.displayArtifacts(d,[mesh,{...quality,group:'other'}],'job'),/identity/);
 const q={schema:'pulmo.motion-display/1',ct_sha256:'ct',lobes_mask_sha256:'mask',display_sha256:'mesh',display_only:true,review:'PENDING',clinical_navigation_allowed:false,model_from_ras_mm:matrix,ras_from_model:matrix,triangles:5,layers:Object.fromEntries(names.map(l=>[l,{source_voxels:100,volume_difference_fraction:.02,closed_edges:true,display_triangles:1,display_vertices:3}]))};
 const parsed={triangles:5,layers:names.map(name=>({name,idx:[0,1,2],pos:Array(9).fill(0)}))};
 assert.doesNotThrow(()=>api.validateDisplayQuality(d,q,parsed));
 q.refinement={profile:"AR01-03/1",native_spacing_mm:[.55,.55,2],source_lobes:Object.fromEntries(names.map(l=>[l,{source_voxels:100}])),partition:{state:"SHARED_PARTITION",overlap_samples:0,unassigned_inside_samples:0,outside_samples:0,new_contact_pairs:[]}};
 for(const l of names)q.layers[l].fairing={max_shift_mm:.3,free_vertex_laplacian_rms_before_mm:.5,free_vertex_laplacian_rms_after_mm:.3,triangle_orientation_guard_passed:true};
 assert.doesNotThrow(()=>api.validateDisplayQuality(d,q,parsed));
 q.refinement.partition.overlap_samples=1;assert.throws(()=>api.validateDisplayQuality(d,q,parsed),/partition/);q.refinement.partition.overlap_samples=0;
 q.layers.RML.fairing.max_shift_mm=1;assert.throws(()=>api.validateDisplayQuality(d,q,parsed),/fairing/);q.layers.RML.fairing.max_shift_mm=.3;
 q.refinement.partition.state="LEGACY_FALLBACK";assert.doesNotThrow(()=>api.validateDisplayQuality(d,q,parsed));
 q.layers.RML.volume_difference_fraction=.21;assert.throws(()=>api.validateDisplayQuality(d,q,parsed),/RML/);
 q.layers.RML.volume_difference_fraction=.02;q.refinement.profile="AR07/1";q.refinement.partition.state="SHARED_PARTITION";
 const stats={rms_mm:.5,median_mm:.4,p95_mm:.9,sample_max_mm:1.5,within_voxel_diagonal_fraction:1};
 for(const n of names)q.layers[n].fidelity={method:"BIDIRECTIONAL_AREA_SAMPLED_NEAREST_POINT/1",samples_per_direction:24000,source_face_area_mm2:100,display_area_mm2:99,voxel_diagonal_mm:Math.hypot(.55,.55,2),candidate_p95_limit_mm:2*Math.hypot(.55,.55,2),state:"WITHIN_DESCRIPTIVE_GUARD",display_to_source:{...stats},source_to_display:{...stats},unfaired_candidate:{display_to_source:{...stats},source_to_display:{...stats}}};
 assert.doesNotThrow(()=>api.validateDisplayQuality(d,q,parsed));
 q.layers.RML.fidelity.display_to_source.p95_mm=1.2;assert.throws(()=>api.validateDisplayQuality(d,q,parsed),/fidelity guard/);

});

test('loop eligibility checks each lobe, not just net total volume',async()=>{
 await import('../../experimental/anatomy/hosted-dynamic.js');
 const api=globalThis.PulmoHostedDynamic,frame=(v,q)=>({volume_ml:v,flow_L_s:q});
 const first=frame([800,800,800,800,800],[0,0,0,0,0]);
 const result=last=>({last_cycle:{frames:[first,last]}});
 assert.equal(api.periodicity(result(frame([800.01,800,800,800,800],[.00001,0,0,0,0]))).periodic,true);
 assert.equal(api.periodicity(result(frame([801,799,800,800,800],[0,0,0,0,0]))).periodic,false);
 assert.equal(api.periodicity(result(frame(first.volume_ml,[.01,-.01,0,0,0]))).periodic,false);
});

test('AR.04–06: source context must use the exact CT and metric frame, never invent a network',async()=>{
 await import('../../experimental/anatomy/hosted-coupled-respiration.js');
 const api=globalThis.PulmoHostedCoupledRespiration,matrix=[[.001,0,0,0],[0,0,.001,0],[0,-.001,0,0],[0,0,0,1]],inverse=[[1000,0,0,0],[0,0,-1000,0],[0,1000,0,0],[0,0,0,1]];
 const data={ct_sha256:"ct",source_geometry:{model_from_ras_mm:matrix,ras_from_model:inverse}},a={schema:"pulmo.computational-atlas/1",ct_sha256:"ct",clinical_navigation_allowed:false},q={schema:"pulmo.atlas-surfaces/1",ct_sha256:"ct",clinical_navigation_allowed:false,glb:"atlas.glb",glb_units:"m",model_from_ras_mm:matrix,ras_from_model:inverse,triangles:2,layers:{airway:{state:"SURFACE_REVIEW_PENDING",source_voxels:5,faces:1}}},airway={name:"airway",idx:[0,1,2]},parsed={triangles:2,layers:[airway,{name:"LUL",idx:[0,1,2]}]};
 assert.deepEqual(api.contextLayers(data,a,q,parsed),[airway]);
 assert.throws(()=>api.contextLayers(data,a,{...q,ct_sha256:"wrong"},parsed),/identity/);
 assert.throws(()=>api.contextLayers(data,a,{...q,ras_from_model:matrix},parsed),/frame/);
 assert.throws(()=>api.contextLayers(data,a,{...q,layers:{}},parsed),/audit/);
 assert.throws(()=>api.contextLayers(data,a,q,{...parsed,layers:[parsed.layers[1]]}),/No source/);
 // Actual pre-R5 native publisher contract: no source_voxels, but native
 // mask volume, full grid matrix, source hash and stage audit are published.
 const sha="a".repeat(64),legacyAtlas={...a,profile:{version:"R4.3-R4.6/1",surface:"native-lewiner-0.5"},voxel_to_ras_mm:[[.8,0,0,0],[0,1.1,0,0],[0,0,2.4,0],[0,0,0,1]],sources:{airway:{state:"AVAILABLE",path:"airway.nii.gz",sha256:sha}},stages:{"R4.6":{layers:{airway:{state:"SURFACE_REVIEW_PENDING"}}}}};
 const legacy={...q,layers:{airway:{state:"SURFACE_REVIEW_PENDING",faces:1,source_mask_sha256:sha,mask_volume_mm3:5*.8*1.1*2.4,method:"Native Lewiner 0.5; zero padding; no smoothing or repair",review:"PENDING"}}};
 assert.deepEqual(api.contextLayers(data,legacyAtlas,legacy,parsed),[airway]);
 for(const edit of [v=>v.layers.airway.source_mask_sha256="b".repeat(64),v=>v.layers.airway.faces=2,v=>v.layers.airway.mask_volume_mm3*=1.1,v=>v.layers.airway.source_voxels=0,v=>v.layers.airway.source_voxels=null,v=>delete v.layers.airway.mask_volume_mm3]){
  const altered=structuredClone(legacy);edit(altered);assert.throws(()=>api.contextLayers(data,legacyAtlas,altered,parsed),/audit mismatch/);
 }
 assert.throws(()=>api.contextLayers(data,{...legacyAtlas,profile:{}},legacy,parsed),/voxel evidence/);
 assert.throws(()=>api.contextLayers(data,{...legacyAtlas,voxel_to_ras_mm:[[0,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]},legacy,parsed),/voxel evidence/);
 const first={axial_displacement_mm:[-8,0],transverse_R_amplitude:.1,transverse_A_amplitude:.02},last={axial_displacement_mm:[-12,0],transverse_R_amplitude:.2,transverse_A_amplitude:.04};
 const original=JSON.stringify([first,last]);assert.equal(api.interpolateMotion(first,last,0),first);assert.equal(api.interpolateMotion(first,last,1),last);
 const mid=api.interpolateMotion(first,last,.5);assert.deepEqual(mid.axial_displacement_mm,[-10,0]);assert.ok(Math.abs(mid.transverse_R_amplitude-.15)<1e-10);assert.equal(JSON.stringify([first,last]),original);
 assert.deepEqual(api.cameraViews.posterior,[Math.PI,0]);assert.deepEqual(api.cameraViews.superior,[0,-Math.PI/2]);
});

test('optional source context refuses stale atlas inventory and fails without requesting mesh bytes',async()=>{
 const {c}=env();const a={...artifact("atlas/quality.json"),sha256:"atlas",bytes:100},m={...artifact("atlas/surfaces/atlas.glb"),sha256:"mesh",bytes:100},q={...artifact("atlas/surfaces/quality.json"),sha256:"quality",bytes:100};
 c.assets=[a,m,q];c.epoch=1;c.inspection={id:"case-a",required:[a]};c.TextDecoder=TextDecoder;let calls=[];
 c.client={valid:()=>true,asset:async(id,x)=>{calls.push(x.name);return new TextEncoder().encode(JSON.stringify({assets:{[m.name]:{sha256:"wrong",bytes:100},[q.name]:{sha256:"quality",bytes:100}}}));}};c.campusAccess={revalidate:async()=>true};
 const read=c.sourceContextLoader({atlas_quality_sha256:"atlas"},"case-a",1);await assert.rejects(read,/identity/);assert.deepEqual(calls,[a.name]);assert.equal(c.inspection.required.length,1);
 c.epoch=2;await assert.rejects(read,/closed/);c.assets=[a];assert.equal(c.sourceContextLoader({atlas_quality_sha256:"atlas"},"case-a",2),null);
});

test("AR08 verifies envelope evidence against all frame bounds",async()=>{
 await import("../../experimental/anatomy/hosted-coupled-respiration.js");const api=globalThis.PulmoHostedCoupledRespiration;
 const p={constraint_profile:"APEX_TO_BASE/1",max_diaphragm_displacement_mm:3,max_lateral_displacement_mm:1,max_AP_displacement_mm:2,apical_strain_fraction:0};
 const k=Array.from({length:13},(_,i)=>i),lim=Array.from({length:12},(_,i)=>.35*(1-i/11));
 const f={deformation:{transverse_R_amplitude:.1,transverse_A_amplitude:.2,axial_displacement_mm:Array(13).fill(0),axial_strain:Array(12).fill(0)}};
 const d={parameters:{boundary:p},source_geometry:{knots_superior_mm:k,acquisition_half_extent_RA_mm:[10,10]},last_cycle:{frames:[f]},boundary_evidence:{profile:p.constraint_profile,state:"WITHIN_ASSUMED_ENVELOPE",measured_boundary:false,axial_strain_limits_by_slab:lim,observed_max_abs_strain_by_slab:Array(12).fill(0),observed_max_lateral_displacement_bound_mm:1,observed_max_AP_displacement_bound_mm:2,observed_max_abs_inferior_displacement_mm:0}};
 assert.ok(api.validateBoundaryEvidence(d));f.deformation.transverse_R_amplitude=.11;assert.throws(()=>api.validateBoundaryEvidence(d),/envelope/);
});

test('AR09-10 network evidence ties exact regional metrics to source graph and frame',async()=>{
 await import('../../experimental/anatomy/hosted-coupled-respiration.js');
 const api=globalThis.PulmoHostedCoupledRespiration,names=['LUL','LLL','RUL','RML','RLL'];
 const metric={length_ratio:1.04,effective_area_ratio:1.02,rms_midpoint_displacement_mm:1,max_sample_midpoint_displacement_mm:2};
 const lobes=Object.fromEntries(names.map((l,i)=>[l,{sampled_edges:i?0:3,eligible_edges:i?0:3,eligible_source_length_mm:i?0:4,sampled_source_length_mm:i?0:4}]));
 const net={state:'REVIEW_PENDING',source_edges:3,eligible_edges:3,excluded_edges:0,sampled_edges:3,lobes,frames:[{time_s:0,total:metric,lobes:Object.fromEntries(names.map((l,i)=>[l,i?null:{...metric}]))}]};
 const d={last_cycle:{frames:[{time_s:0}]},network_motion:{profile:'AR09-10/1',geometry_only:true,feedback_applied:false,source_graph_sha256:'graph',state:'PARTIAL_REVIEW_PENDING',networks:{airway:net,artery:{state:'UNAVAILABLE',reason:'missing'},vein:{state:'REJECTED',reason:'invalid'}}}};
 const assets=[{name:'atlas/network-graph.json',group:'anatomy',sha256:'graph'}];
 assert.equal(api.validateNetworkEvidence(d,assets),true);
 assert.throws(()=>api.validateNetworkEvidence(d,[]),/identity/);
 for(const mutate of [x=>x.network_motion.networks.airway.frames[0].time_s=1,x=>x.network_motion.networks.airway.frames[0].lobes.LLL=metric,x=>x.network_motion.networks.airway.frames[0].total.effective_area_ratio=-1,x=>x.network_motion.networks.airway.lobes.LUL.sampled_edges=2049]){
  const altered=structuredClone(d);mutate(altered);assert.throws(()=>api.validateNetworkEvidence(altered,assets));
 }
});

test('AR11-12 verifies source identity, contact budgets, map probes and exact frame',async()=>{
 await import('../../experimental/anatomy/hosted-coupled-respiration.js');
 const api=globalThis.PulmoHostedCoupledRespiration,names=['LUL','LLL','RUL','RML','RLL'];
 const pairs=names.flatMap((l,i)=>names.slice(i+1).map(r=>l+':'+r));
 const contacts=Object.fromEntries(pairs.map(k=>[k,{state:'NO_SOURCE_CONTACT',source_faces_by_axis:[0,0,0],source_area_mm2:0,sampled_faces:0}]));
 contacts['LUL:LLL']={state:'LABEL_CONTACT_REVIEW_PENDING',source_faces_by_axis:[600,0,0],source_area_mm2:600,sampled_faces:512};
 const interfaces=Object.fromEntries(pairs.map(k=>[k,k==='LUL:LLL'?{mapped_area_ratio:1.04,rms_marker_slip_mm:.1,max_sample_marker_slip_mm:.2,clipped_samples:0,directional_samples:512}:null]));
 const regions=Object.fromEntries(names.map(l=>[l,{fine_fraction:.04,coarse_fraction:.03,sampling_delta_fraction:.01,published_delta_fraction:0}]));
 const d={lobes_mask_sha256:'mask',source_geometry:{voxel_counts:Object.fromEntries(names.map(l=>[l,1000]))},last_cycle:{frames:[{time_s:0,deformation:{jacobian_min:1,jacobian_max:1.1,achieved_voxel_center_volume_fraction:names.map(()=>.04)}}]},interface_motion:{profile:'AR11-12/1',lobes_mask_sha256:'mask',geometry_only:true,feedback_applied:false,sliding_mechanics_solved:false,slip_model:"DIFFERENTIAL_ISOTROPIC_TARGET_STRETCH/1",sampled_lobe_centroids_ras_mm:Object.fromEntries(names.map(l=>[l,[0,0,0]])),native_patch_fraction:.9,face_cap_per_pair_axis:512,voxel_cap_per_lobe:1024,probe_count:56,voxel_samples:Object.fromEntries(names.map(l=>[l,{source_voxels:1000,fine:1000,coarse:250}])),contacts,frames:[{time_s:0,interfaces,verification:{minimum_probe_jacobian:1,maximum_probe_jacobian:1.1,max_determinant_error:1e-10,max_inverse_error_mm:1e-10,lobes:regions}}],state:'WITHIN_DESCRIPTIVE_TOLERANCE'}};
 assert.equal(api.validateInterfaceEvidence(d),true);
 for(const alter of [x=>x.lobes_mask_sha256='wrong',x=>x.interface_motion.contacts['LUL:LLL'].sampled_faces=513,x=>x.interface_motion.frames[0].time_s=1,x=>x.interface_motion.frames[0].verification.max_inverse_error_mm=.1,x=>x.interface_motion.frames[0].verification.lobes.LUL.published_delta_fraction=.3,x=>x.interface_motion.sliding_mechanics_solved=true]){
  const m=structuredClone(d);alter(m);assert.throws(()=>api.validateInterfaceEvidence(m));
 }
});

test('AR13–14 independent browser audit checks both grids and rejects tampering',()=>{
 const ctx={};vm.createContext(ctx);vm.runInContext(fs.readFileSync('experimental/anatomy/hosted-temporal-audit.js','utf8'),ctx);
 const api=ctx.PulmoHostedTemporalAudit,lobes=['LUL','LLL','RUL','RML','RLL'];
 const vec=v=>Array(5).fill(v),m={steps_per_cycle:40,cycles:1,period_s:4,pleural_pressure_swing_Pa:0,airway_opening_pressure_Pa:0,central_resistance_Pa_s_m3:200000,lobes:Object.fromEntries(lobes.map(l=>[l,{reference_gas_volume_ml:800,compliance_ml_Pa:.5,resistance_Pa_s_m3:800000,regional_effort_factor:1}]))};
 const p={mechanics:m,feedback:{radius_exponent:1/3,length_exponent:1/3}},rows=n=>Array.from({length:n+1},(_,i)=>({time_s:i*4/n,total_flow_L_s:0,pressure_trachea_Pa:0,pressure_balance_residual_Pa:0,volume_ml:vec(800),flow_L_s:vec(0),pleural_pressure_Pa:vec(0),alveolar_pressure_Pa:vec(0),effective_resistance_Pa_s_m3:vec(800000),mapped_fraction:vec(0)}));
 const primary=rows(40),alternate=rows(80),frames=primary.map(({mapped_fraction,...f})=>({...f,volume_change_fraction:vec(0),deformation:{achieved_voxel_center_volume_fraction:mapped_fraction,target_volume_fraction:vec(0),residual_fraction:vec(0),max_abs_residual_fraction:0}}));
 const a={profile:'AR13-14/1',lobes_mask_sha256:'a'.repeat(64),primary_steps_per_cycle:40,alternate_steps_per_cycle:80,simulated_cycles:1,period_s:4,primary_solution_replaced:false,clinical_validation:false,thresholds:{volume_reference_fraction:.01,flow_peak_fraction:.1,mapped_volume_fraction:.01,tracheal_pressure_scale_fraction:.05},primary_balance:api.balance(primary,p,40),alternate_balance:api.balance(alternate,p,80),alternate_frames:alternate,comparison:api.comparison(primary,alternate,p),state:'WITHIN_DESCRIPTIVE_TOLERANCE'};
 const d={parameters:p,lobes_mask_sha256:a.lobes_mask_sha256,last_cycle:{frames,summary:Object.fromEntries(lobes.map(l=>[l,{inspired_ml:0,expired_ml:0}]))},temporal_audit:a};
 assert.equal(api.validate(d),true);assert.equal(api.alternateSteps(p),80);
 for(const key of ['volume_ml','flow_L_s','mapped_fraction','effective_resistance_Pa_s_m3']){const bad=structuredClone(d);bad.temporal_audit.alternate_frames[2][key][0]+=1;assert.throws(()=>api.validate(bad));}
 const bad=structuredClone(d);bad.temporal_audit.comparison.lobes.LUL.max_volume_difference_ml=1;assert.throws(()=>api.validate(bad));
 const unavailable=structuredClone(d);Object.assign(unavailable.temporal_audit,{state:'ALTERNATE_RUN_UNAVAILABLE',reason:'ALTERNATE_SOLVER_REJECTED'});for(const k of ['alternate_frames','alternate_balance','comparison'])delete unavailable.temporal_audit[k];assert.equal(api.validate(unavailable),true);
});

test("network render scenes draw only selected layers and cutaway never depth-occludes networks",async()=>{
 await import("../../experimental/anatomy/hosted-coupled-respiration.js");const api=globalThis.PulmoHostedCoupledRespiration;
 let draws=[],depth=true,opacity=1,blend=false,vaoCreated=0,vaoDeleted=0;const gl=new Proxy({
  getShaderParameter:()=>true,getProgramParameter:()=>true,getUniformLocation:(_,v)=>v,
  createBuffer:()=>({}),createVertexArray:()=>({id:++vaoCreated}),deleteVertexArray:()=>{vaoDeleted++;},createShader:()=>({}),createProgram:()=>({}),getError:()=>0,NO_ERROR:0,isContextLost:()=>false,
  BLEND:100,depthMask:v=>{depth=v;},enable:v=>{if(v===100)blend=true;},disable:v=>{if(v===100)blend=false;},
  uniform1f:(key,v)=>{if(key==="opacity")opacity=v;},drawElements:()=>draws.push({depth,opacity,blend})
 },{get:(o,k)=>k in o?o[k]:(typeof k==="string"&&k===k.toUpperCase()?k:()=>{})});
 const canvas={width:400,height:300,clientWidth:400,clientHeight:300,dataset:{},getContext:()=>gl};
 const layer=(name,x)=>({name,pos:new Float32Array([x,0,0,x+.01,.02,0,x,.02,.01]),nor:new Float32Array([0,0,1,0,0,1,0,0,1]),idx:new Uint32Array([0,1,2])});
 const matrix=[[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]],data={source_geometry:{model_from_ras_mm:matrix,ras_from_model:matrix,transverse_pivot_RA_mm:[0,0],acquisition_half_extent_RA_mm:[20,20],knots_superior_mm:Array.from({length:13},(_,i)=>i)},parameters:{boundary:{max_radial_wall_displacement_mm:15,max_diaphragm_displacement_mm:20}}};
 const names=["LUL","LLL","RUL","RML","RLL"],surface=api.create(canvas,{layers:names.map((n,i)=>layer(n,i*.03)),center:[0,0,0],extent:.1},data);
 const f={deformation:{axial_displacement_mm:Array(13).fill(0),transverse_R_amplitude:0,transverse_A_amplitude:0}};
 const paint=scene=>{draws=[];surface.paint(f,-1,0,0,1,false,"tissue",{scene});return canvas.dataset.renderLayers;};
 assert.equal(paint("unavailable"),"");assert.equal(draws.length,0);
 surface.setContext(["airway","artery","vein"].map((n,i)=>layer(n,i*.02)));
 assert.equal(paint("lungs"),names.join(","));assert.equal(draws.length,5);
 assert.equal(paint("cutaway"),[...names,"airway","artery","vein"].join(","));assert.equal(draws.length,8);
 assert.ok(draws.slice(0,5).every(d=>!d.depth&&d.opacity<.3&&d.blend));assert.ok(draws.slice(5).every(d=>d.depth&&d.opacity===1&&!d.blend));
 assert.equal(paint("networks"),"airway,artery,vein");assert.equal(draws.length,3);
 for(const n of ["airway","artery","vein"]){assert.equal(paint(n),n);assert.equal(draws.length,1);}
 draws=[];surface.paint(f,-1,0,0,1,false,"displacement",{scene:"lungs",compare:true});assert.equal(draws.length,10);assert.equal(canvas.dataset.sourceComparison,"split");assert.equal(canvas.dataset.renderMaterial,"displacement");assert.equal(canvas.dataset.renderLayers,names.join(","));
 draws=[];surface.paint(f,-1,0,0,1,false,"expansion",{scene:"lungs",guide:true});assert.equal(draws.length,7);assert.equal(canvas.dataset.sourceComparison,"off");
 const allocated=vaoCreated;paint("lungs");assert.equal(vaoCreated,allocated,"VAOs must be reused");surface.clear();assert.equal(vaoDeleted,vaoCreated,"all VAOs cleaned up");
});

test("source context fast path binds all downloads to same atlas and keeps one inspection",async()=>{
 const {c}=env(),a={...artifact("atlas/quality.json"),sha256:"atlas",bytes:100},m={...artifact("atlas/surfaces/atlas.glb"),sha256:"mesh",bytes:100},q={...artifact("atlas/surfaces/quality.json"),sha256:"quality",bytes:100};
 c.assets=[a,m,q];c.epoch=1;c.inspection={id:"case-a",required:[a]};c.TextDecoder=TextDecoder;c.caps={release_features:["network_context_fastpath"]};const calls=[],progress=[];
 c.client={valid:()=>true,asset:()=>{throw Error("Full catalogue transfer unexpected");},contextAsset:async(id,x,sha)=>{assert.equal(id,"case-a");assert.equal(sha,"atlas");assert.equal(c.inspection.contextLoading,true);calls.push(x.name);return new TextEncoder().encode(JSON.stringify(x===a?{assets:{[m.name]:{sha256:"mesh",bytes:100},[q.name]:{sha256:"quality",bytes:100}}}:{}));}};
 c.campusAccess={revalidate:()=>{throw Error("Repeated full revalidation unexpected");}};c.PulmoHostedAtlas={parse:x=>x};c.PulmoHostedCoupledRespiration={contextLayers:()=>["verified layers"]};
 const result=await c.sourceContextLoader({atlas_quality_sha256:"atlas"},"case-a",1)(x=>progress.push(x));
 assert.deepEqual(result,["verified layers"]);assert.deepEqual(calls,[a.name,q.name,m.name]);assert.equal(c.inspection.contextLoading,false);assert.equal(c.inspection.required.length,3);assert.equal(progress.length,3);
});

test("LL.01 reference ontology is acyclic, includes five lobes, 18 conventional segment labels and variant branches",async()=>{
 await import("../../experimental/anatomy/hosted-anatomy-registry.js");const api=globalThis.PulmoAnatomyRegistry;
 const rows=api.taxonomy,ids=new Set(rows.map(r=>r.id));assert.equal(ids.size,rows.length);
 for(const r of rows){assert.ok(!r.parent||ids.has(r.parent));assert.ok(api.path(r.id).length>0);assert.ok(api.refs[r.reference]);}
 assert.equal(rows.filter(r=>r.kind==="lobe").length,5);
 assert.equal(rows.filter(r=>r.kind==="segment").length,18);
 assert.equal(rows.filter(r=>r.kind==="segmental bronchus").length,18);
 assert.ok(api.path("RB6").includes("Right lower lobe bronchus"));
 assert.ok(api.path("LB5").includes("Lingular division"));
 assert.match(rows.find(r=>r.id==="LB7+8").variant,/separate LB7 and LB8/);
 assert.equal(rows.filter(r=>r.id==="LB7"||r.id==="LB8").length,0,"variants must not be simultaneously asserted");
 const report=api.referenceOnly();
 assert.equal(api.coverage(report).reconstructed,0);assert.equal(api.coverage(report).native,0);
 assert.ok(api.selectRows(report,{query:"LB8"}).some(r=>r.id==="LB7+8"));
 assert.ok(report.rows.some(r=>r.id==="pulmonary-capillaries"&&r.status==="REFERENCE"));
 assert.ok(report.rows.some(r=>r.id==="diaphragm"&&r.status==="REFERENCE"&&!r.geometry));
});
test("LL.02 publication-bound layer coverage never promotes named segments or a missing pulmonary network",async()=>{
 await import("../../experimental/anatomy/hosted-anatomy-registry.js");const api=globalThis.PulmoAnatomyRegistry;
 const ct="a".repeat(64),meta=(name,d)=>({group:"anatomy",name,sha256:d.repeat(64),bytes:100,asset_id:d.repeat(64)});
 const a=meta("atlas/quality.json","b"),q=meta("atlas/surfaces/quality.json","c"),g=meta("atlas/surfaces/atlas.glb","d"),mask=meta("lung-model/lobes.nii.gz","e"),ar=meta("airway.nii.gz","f"),terr=meta("atlas/terminal-territories.nii.gz","1"),graph=meta("atlas/network-graph.json","2");
 const inventory=[a,q,g,mask,ar,terr,graph],pub=x=>({sha256:x.sha256,bytes:x.bytes}),manifest=Object.fromEntries(inventory.map(x=>[x.name,pub(x)]));
 const atlas={schema:"pulmo.computational-atlas/1",ct_sha256:ct,state:"PARTIAL_REVIEW_PENDING",review:"PENDING",clinical_validation:false,clinical_navigation_allowed:false,voxel_to_ras_mm:[[1,0,0,0],[0,2,0,0],[0,0,3,0],[0,0,0,1]],sources:{lobes:{state:"AVAILABLE",path:mask.name,sha256:mask.sha256},airway:{state:"AVAILABLE",path:ar.name,sha256:ar.sha256}},assets:Object.fromEntries([q,g,terr,graph].map(x=>[x.name,pub(x)])),stages:{"R4.3":{territory_state:"ESTIMATED_REVIEW_PENDING",assigned_voxels:100,unassigned_voxels:50},"R4.5":{networks:{airway:{nodes:10,branches:2,state:"REVIEW_PENDING"}}},"R4.6":{layers:{RUL:{state:"SURFACE_REVIEW_PENDING"},RML:{state:"BLOCKED"},airway:{state:"SURFACE_REVIEW_PENDING"}}}}};
 const layer=(mask,label,state="SURFACE_REVIEW_PENDING",num=100)=>({source_mask_sha256:mask.sha256,source_label:label,source_voxels:num,faces:5,state});
 const quality={schema:"pulmo.atlas-surfaces/1",ct_sha256:ct,glb:"atlas.glb",glb_units:"m",clinical_navigation_allowed:false,layers:{RUL:layer(mask,3),RML:layer(mask,4,"BLOCKED"),airway:layer(ar,null),RLL:layer(mask,5,"BLOCKED",0)}};
 const spec={caseId:"case-a",ct,inventory,atlas,quality,atlasMeta:a,qualityMeta:q,manifest};
 const report=api.assess(spec),by=id=>report.rows.find(r=>r.id===id);
 assert.deepEqual(api.coverage(report),{total:8,reconstructed:3,native:2,unresolved:5,reference:145,modeled:1});
 assert.equal(by("RUL").status,"RECONSTRUCTED");assert.ok(by("RUL").geometry);assert.equal(by("RUL").caseEvidence.mask_volume_ml,.6);
 assert.equal(by("RML").status,"RECONSTRUCTED");assert.equal(by("RML").geometry,false);
 assert.equal(by("artery").status,"UNRESOLVED");assert.equal(by("RLL").status,"UNRESOLVED");
 assert.equal(by("RB1").status,"REFERENCE");assert.equal(by("RS1").status,"REFERENCE");assert.equal(by("RB1-subsegmental").status,"REFERENCE");assert.equal(by("terminal-territories").status,"MODELED");
 assert.equal(by("airway").caseEvidence.reported_nodes,10);assert.match(by("airway").caseEvidence.naming,/Anonymous/);
 assert.equal(by("diaphragm").caseEvidence,null);assert.equal(by("heart").geometry,false);
 assert.throws(()=>api.assess({...spec,ct:"3".repeat(64)}),/identity/);
 assert.throws(()=>api.assess({...spec,atlas:{...atlas,clinical_navigation_allowed:true}}),/identity/);
 assert.throws(()=>api.assess({...spec,manifest:{...manifest,[q.name]:pub(g)}}),/quality identity/);
 const corrupt=structuredClone(quality);corrupt.layers.RUL.source_label=4;
 const bad=api.assess({...spec,quality:corrupt});assert.equal(bad.rows.find(r=>r.id==="RUL").status,"UNRESOLVED");assert.equal(bad.rows.find(r=>r.id==="RUL").geometry,false);
 const noMesh=api.assess({...spec,inventory:inventory.filter(x=>x!==g)});assert.equal(api.coverage(noMesh).native,0);
 const noQuality=api.assess({...spec,quality:null,qualityMeta:null});assert.equal(api.coverage(noQuality).reconstructed,0);
 const noTerritory=api.assess({...spec,inventory:inventory.filter(x=>x!==terr)});assert.equal(noTerritory.rows.find(r=>r.id==="terminal-territories").status,"UNRESOLVED");
 assert.notEqual(api.inventoryKey("case-a",ct,inventory),api.inventoryKey("case-b",ct,inventory));assert.notEqual(api.inventoryKey("case-a",ct,inventory),api.inventoryKey("case-a",ct,inventory.filter(x=>x!==q)));
});
test("LL.03–04 native anatomy scene presets select exact available layer names and fit only selected geometry",async()=>{
 await import("../../experimental/anatomy/hosted-atlas-view.js");const api=globalThis.PulmoHostedAtlas;
 const l=(name,x)=>({name,pos:new Float32Array([x,0,0,x+1,0,0,x,1,0])}),ls=[l("LUL",0),l("RUL",10),l("airway",3),l("vein",5)];
 assert.deepEqual(api.sceneLayers(ls,"lungs").present.map(x=>x.name),["LUL","RUL"]);
 assert.deepEqual(api.sceneLayers(ls,"networks").present.map(x=>x.name),["airway","vein"]);
 assert.deepEqual(api.sceneLayers(ls,"artery").missing,["artery"]);assert.equal(api.sceneLayers(ls,"artery").present.length,0);
 assert.equal(api.sceneLayers(ls,"airway").present.length,1);const fit=api.layerFit(api.sceneLayers(ls,"airway").present);
 assert.deepEqual(fit.center,[3.5,.5,0]);assert.ok(fit.radius<api.layerFit(ls).radius);assert.equal(api.layerFit([]),null);
 assert.deepEqual(api.sceneLayers(ls,"context").missing,["LLL","RML","RLL","artery"]);
});

test("LL.06–08 field values follow the analytic map and stable cycle scales",async()=>{
 await import("../../experimental/anatomy/hosted-living-mechanics.js");const a=globalThis.PulmoLivingMechanics;
 const g={knots_superior_mm:Array.from({length:13},(_,i)=>10*i),transverse_pivot_RA_mm:[0,0],acquisition_half_extent_RA_mm:[80,100]},m={axial_displacement_mm:Array.from({length:13},(_,i)=>i-12),transverse_R_amplitude:.12,transverse_A_amplitude:.08};
 const f=a.pointField([20,30,35],g,m),t=(120-35)/120;
 assert.ok(Math.abs(f.jacobian-(1+.12*t)*(1+.08*t)*1.1)<1e-12);
 assert.ok(Math.abs(f.displacement_mm-Math.hypot(20*.12*t,30*.08*t,-8.5))<1e-12);
 const b=a.boundaryFrame(g,m);assert.equal(b.inferior_signed_mm,-12);assert.equal(b.lateral_bound_mm,9.6);assert.equal(b.AP_bound_mm,8);
 assert.equal(a.pointField([20,30,120],g,m).displacement_mm,0);
 const d={source_geometry:g,last_cycle:{frames:[{deformation:m},{deformation:m}]}},scale=a.motionBounds(d);assert.ok(scale.displacement>=f.displacement_mm&&scale.expansion>=Math.abs(f.jacobian-1));
 assert.equal(a.seam(d).periodic,true);const bad=structuredClone(d);bad.last_cycle.frames[1].deformation=structuredClone(m);bad.last_cycle.frames[1].deformation.axial_displacement_mm[0]-=1;assert.equal(a.seam(bad).periodic,false);
});
test("LL.09 keeps missing source network and interface metrics unavailable",async()=>{
 const a=globalThis.PulmoLivingMechanics;
 const row={length_ratio:1.04,effective_area_ratio:1.03,rms_midpoint_displacement_mm:2,max_sample_midpoint_displacement_mm:3},n={frames:[{total:row,lobes:{LUL:row,LLL:null}},{total:row,lobes:{LUL:row,LLL:null}}],lobes:{LUL:{sampled_edges:2}}};
 const d={network_motion:{networks:{airway:n,artery:{state:"UNAVAILABLE"},vein:{state:"REJECTED"}}},interface_motion:{contacts:{"LUL:LLL":{sampled_faces:2},"RUL:RML":{sampled_faces:0}},frames:[{interfaces:{"LUL:LLL":{mapped_area_ratio:1.01}}},{interfaces:{"LUL:LLL":{mapped_area_ratio:1.02}}}]}};
 assert.deepEqual(a.networkSeries(d,-1).map(v=>v.name),["airway"]);assert.equal(a.networkSeries(d,1).length,0);assert.equal(a.interfaceSeries(d,0)[0].rows[1],1.02);assert.equal(a.interfaceSeries(d,2).length,0);
});
test("LL.10 single playback clock retains exact frame values, continuous phase and finite cycle boundaries",async()=>{
 const a=globalThis.PulmoLivingMechanics,frames=[{time_s:0,volume_ml:[4,3]},{time_s:1,volume_ml:[5,2]},{time_s:2,volume_ml:[7,1]},{time_s:4,volume_ml:[4,3]}],d={last_cycle:{frames}};
 assert.deepEqual(a.extrema(d,0),{min:0,max:2});assert.deepEqual(a.extrema(d,1),{min:2,max:0});
 assert.deepEqual(a.playback(frames,5.5,true),{index:1,after:2,fraction:.5,local:1.5,absolute:5.5,repeat:1,ended:false});assert.equal(a.playback(frames,4,false).ended,true);
 assert.equal(a.playback(frames,4,true).index,0);assert.equal(a.playback(frames,4,true).repeat,1);assert.equal(a.cardiacClock(1.25,60).phase,.25);assert.equal(a.cardiacClock(5.5,60).beat,6);assert.throws(()=>a.cardiacClock(1,0));
});

test("cutaway keeps verified lobes during unavailable context; isolated views never substitute lungs",async()=>{
 await import("../../experimental/anatomy/hosted-dynamic.js");const resolve=globalThis.PulmoHostedDynamic.resolveContextScene;
 assert.equal(resolve("cutaway",null),"lungs");assert.equal(resolve("cutaway",[]),"lungs");
 for(const name of ["airway","artery","vein","networks"])assert.equal(resolve(name,null),"unavailable");
 assert.equal(resolve("cutaway",["airway"]),"cutaway");assert.equal(resolve("airway",["airway"]),"airway");assert.equal(resolve("artery",["airway"]),"unavailable");assert.equal(resolve("lungs",["airway"]),"lungs");
});
