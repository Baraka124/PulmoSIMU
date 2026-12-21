/* Native GLB surfaces transformed by the source-linked RAS kinematic map. */
(function(root,factory){const api=factory();if(typeof module==="object"&&module.exports)module.exports=api;else root.PulmoHostedCoupledRespiration=api;})(typeof globalThis!=="undefined"?globalThis:this,function(){
 const lobes=["LUL","LLL","RUL","RML","RLL"],palette=[[.23,.67,.83],[.24,.49,.73],[.86,.68,.31],[.82,.45,.34],[.65,.43,.76]];
 const tissue=lobes.map(()=>[.74,.50,.48]);
 const finite=(v,n)=>Array.isArray(v)&&v.length===n&&v.every(Number.isFinite);
 function mapPoint(p,k,u,pivot,a,b){
  const t=Math.max(0,Math.min(1,(k.at(-1)-p[2])/(k.at(-1)-k[0])));let i=0;
  while(i<k.length-2&&p[2]>k[i+1])i++;
  const alpha=Math.max(0,Math.min(1,(p[2]-k[i])/(k[i+1]-k[i]))),dz=u[i]+alpha*(u[i+1]-u[i]);
  return [pivot[0]+(p[0]-pivot[0])*(1+a*t),pivot[1]+(p[1]-pivot[1])*(1+b*t),p[2]+dz];
 }
 function displayArtifacts(d,assets,group){
  const one=(name,sha)=>assets.find(a=>a.group===group&&a.name===name&&a.sha256===sha&&d.assets?.[name]?.sha256===sha&&d.assets[name].bytes===a.bytes);
  const surface=one("motion-display.glb",d.display_surface_sha256),quality=one("motion-display-quality.json",d.display_quality_sha256);
  if(!group||group==="anatomy"||!surface||!quality)throw Error("Published motion display identity mismatch");
  return {surface,quality};
 }
 function validateDisplayQuality(d,q,parsed){
  const same=(a,b)=>JSON.stringify(a)===JSON.stringify(b);
  if(q?.schema!=="pulmo.motion-display/1"||q.ct_sha256!==d.ct_sha256||q.lobes_mask_sha256!==d.lobes_mask_sha256||q.display_sha256!==d.display_surface_sha256||q.display_only!==true||q.review!=="PENDING"||q.clinical_navigation_allowed!==false||!same(q.model_from_ras_mm,d.source_geometry.model_from_ras_mm)||!same(q.ras_from_model,d.source_geometry.ras_from_model)||parsed.layers.length!==5||parsed.triangles!==q.triangles)throw Error("Motion display quality mismatch");
  for(const name of lobes){const l=q.layers?.[name],m=parsed.layers.find(x=>x.name===name);if(!l||!m||l.source_voxels!==d.source_geometry.voxel_counts?.[name]||!Number.isFinite(l.volume_difference_fraction)||Math.abs(l.volume_difference_fraction)>.20||l.closed_edges!==true||l.display_triangles!==m.idx.length/3||l.display_vertices!==m.pos.length/3)throw Error("Motion display layer quality mismatch: "+name);}
  if(q.refinement!==undefined){
   const r=q.refinement,p=r?.partition,nonnegative=x=>Number.isFinite(x)&&x>=0;
   if(!["AR01-03/1","AR07/1"].includes(r?.profile)||!finite(r.native_spacing_mm,3)||r.native_spacing_mm.some(x=>x<=0)||!["SHARED_PARTITION","LEGACY_FALLBACK"].includes(p?.state)||!lobes.every(l=>r.source_lobes?.[l]?.source_voxels===q.layers[l].source_voxels))throw Error("Motion refinement provenance mismatch");
   if(r.profile==="AR07/1")for(const l of lobes){
    const f=q.layers[l].fidelity,dirs=["display_to_source","source_to_display"];
    if(!f||f.method!=="BIDIRECTIONAL_AREA_SAMPLED_NEAREST_POINT/1"||f.samples_per_direction!==24000||!["WITHIN_DESCRIPTIVE_GUARD","REVIEW_REQUIRED"].includes(f.state)||!["source_face_area_mm2","display_area_mm2","voxel_diagonal_mm","candidate_p95_limit_mm"].every(k=>nonnegative(f[k])&&f[k]>0))throw Error("Motion fidelity metadata mismatch: "+l);
    const diagonal=Math.hypot(...r.native_spacing_mm);if(Math.abs(f.voxel_diagonal_mm-diagonal)>1e-8||Math.abs(f.candidate_p95_limit_mm-Math.max(4,2*diagonal))>1e-8)throw Error("Fidelity sampling scale mismatch: "+l);
    for(const k of dirs){const v=f[k];if(!v||!["rms_mm","median_mm","p95_mm","sample_max_mm","within_voxel_diagonal_fraction"].every(m=>nonnegative(v[m]))||v.median_mm>v.p95_mm||v.p95_mm>v.sample_max_mm||v.within_voxel_diagonal_fraction>1)throw Error("Invalid motion fidelity distance: "+l);}
    if((f.state==="WITHIN_DESCRIPTIVE_GUARD")!==(Math.max(...dirs.map(k=>f[k].p95_mm))<=f.candidate_p95_limit_mm))throw Error("Motion fidelity state mismatch: "+l);
    if(p.state==="SHARED_PARTITION"&&(f.state!=="WITHIN_DESCRIPTIVE_GUARD"||!dirs.every(k=>["rms_mm","p95_mm"].every(m=>nonnegative(f.unfaired_candidate?.[k]?.[m])&&f[k][m]<=f.unfaired_candidate[k][m]+.1500001))))throw Error("Motion fairing fidelity guard mismatch: "+l);
   }
   if(d.interface_motion)for(const [key,row] of Object.entries(d.interface_motion.contacts)){const original=p.source_interfaces?.[key];if(!original||!same(original.faces,row.source_faces_by_axis)||!Number.isFinite(original.area_mm2)||Math.abs(original.area_mm2-row.source_area_mm2)>1e-6*Math.max(1,row.source_area_mm2))throw Error("Interface source contact mismatch");}
   if(p.state==="SHARED_PARTITION"){
    if(!["overlap_samples","unassigned_inside_samples","outside_samples"].every(k=>p[k]===0)||!Array.isArray(p.new_contact_pairs)||p.new_contact_pairs.length)throw Error("Motion shared partition guard mismatch");
    for(const l of lobes){const f=q.layers[l].fairing;if(!f||!nonnegative(f.max_shift_mm)||f.max_shift_mm>.85||!nonnegative(f.free_vertex_laplacian_rms_before_mm)||!nonnegative(f.free_vertex_laplacian_rms_after_mm)||f.free_vertex_laplacian_rms_after_mm>f.free_vertex_laplacian_rms_before_mm+1e-10||f.triangle_orientation_guard_passed!==true)throw Error("Motion exterior fairing guard mismatch: "+l);}
   }
  }
 }
 function validate(d,assets,ct,base,group){
  const match=(name,sha)=>typeof sha==="string"&&assets.some(a=>a.group==="anatomy"&&a.name===name&&a.sha256===sha);
  if(d.schema!=="pulmo.coupled-respiration-experiment/1")throw Error("Coupled surface lineage mismatch");
  if(d.surface_representation==="MASK_DERIVED_DISPLAY"){if(d.parameters?.surface_representation!==d.surface_representation)throw Error("Display representation mismatch");displayArtifacts(d,assets,group);}
  else if(d.parameters?.surface_representation||!match("atlas/surfaces/atlas.glb",d.native_surface_sha256)||!match("atlas/surfaces/quality.json",d.surface_quality_sha256))throw Error("Coupled native surface lineage mismatch");
  base.validate({...d,schema:"pulmo.dynamic-respiration-experiment/1"},assets,ct);
  const g=d.source_geometry,k=g.knots_superior_mm,p=d.parameters?.boundary,m=g.model_from_ras_mm,r=g.ras_from_model;
  const mat=x=>Array.isArray(x)&&x.length===4&&x.every(y=>finite(y,4));
  if(!mat(m)||!mat(r)||!finite(g.transverse_pivot_RA_mm,2)||!finite(g.acquisition_half_extent_RA_mm,2)||g.acquisition_half_extent_RA_mm.some(x=>x<=0)||!p||!Number.isFinite(p.max_radial_wall_displacement_mm)||!Number.isFinite(p.max_diaphragm_displacement_mm)||p.max_radial_wall_displacement_mm<0||p.max_diaphragm_displacement_mm<0)throw Error("Invalid motion frame");
  const linear=[[.001,0,0],[0,0,.001],[0,-.001,0]];
  for(let i=0;i<3;i++)for(let j=0;j<3;j++)if(Math.abs(m[i][j]-linear[i][j])>1e-10)throw Error("Unsupported native model orientation");
  for(let i=0;i<4;i++)for(let j=0;j<4;j++)if(Math.abs(m[i].reduce((s,v,l)=>s+v*r[l][j],0)-(i===j?1:0))>1e-6)throw Error("Inconsistent surface transform");
  if(p.constraint_profile!==undefined)validateBoundaryEvidence(d);
  if(d.network_motion!==undefined)validateNetworkEvidence(d,assets);
  if(d.interface_motion!==undefined)validateInterfaceEvidence(d);
  if(d.temporal_audit!==undefined){if(!globalThis.PulmoHostedTemporalAudit)throw Error("Temporal audit verifier unavailable");globalThis.PulmoHostedTemporalAudit.validate(d);}
  for(const f of d.last_cycle.frames){const x=f.deformation,a=x.transverse_R_amplitude,b=x.transverse_A_amplitude;
   if(!Number.isFinite(a)||!Number.isFinite(b)||Math.abs(a)>.350001||Math.abs(b)>.350001||Math.hypot(a*g.acquisition_half_extent_RA_mm[0],b*g.acquisition_half_extent_RA_mm[1])>p.max_radial_wall_displacement_mm+1e-6||Math.max(...x.axial_displacement_mm.map(Math.abs))>p.max_diaphragm_displacement_mm+1e-6||!finite(f.resistance_ratio,5)||f.resistance_ratio.some(v=>v<=0)||!finite(f.effective_resistance_Pa_s_m3,5)||f.effective_resistance_Pa_s_m3.some(v=>v<=0)||!Number.isInteger(f.coupling_iterations)||f.coupling_iterations<0||f.coupling_iterations>32)throw Error("Coupled boundary or resistance violation");
   const lower=Math.min(1,1+a)*Math.min(1,1+b)*(1+Math.min(...x.axial_strain));if(Math.abs(lower-x.jacobian_min)>1e-6)throw Error("Inconsistent Jacobian bound");
  }return true;
 }
 function validateBoundaryEvidence(d){
  const p=d.parameters.boundary,g=d.source_geometry,k=g.knots_superior_mm,e=d.boundary_evidence,frames=d.last_cycle.frames;
  const within=(x,lo,hi)=>Number.isFinite(x)&&x>=lo&&x<=hi,close=(a,b)=>Number.isFinite(a)&&Math.abs(a-b)<=1e-6;
  if(p.constraint_profile!=="APEX_TO_BASE/1"||!["max_lateral_displacement_mm","max_AP_displacement_mm"].every(k=>within(p[k],0,100))||!within(p.apical_strain_fraction,0,1)||!e||e.profile!==p.constraint_profile||e.state!=="WITHIN_ASSUMED_ENVELOPE"||e.measured_boundary!==false||!finite(e.axial_strain_limits_by_slab,12)||!finite(e.observed_max_abs_strain_by_slab,12))throw Error("Invalid assumed boundary evidence");
  const taper=Array.from({length:12},(_,i)=>1+(p.apical_strain_fraction-1)*i/11),factor=Math.min(.35,p.max_diaphragm_displacement_mm/taper.reduce((sum,v,i)=>sum+v*(k[i+1]-k[i]),0)),limit=taper.map(v=>v*factor);
  if(!limit.every((v,i)=>close(e.axial_strain_limits_by_slab[i],v)))throw Error("Axial envelope evidence mismatch");
  let R=0,A=0,S=0;const observed=Array(12).fill(0);
  for(const f of frames){const m=f.deformation;R=Math.max(R,Math.abs(m.transverse_R_amplitude*g.acquisition_half_extent_RA_mm[0]));A=Math.max(A,Math.abs(m.transverse_A_amplitude*g.acquisition_half_extent_RA_mm[1]));S=Math.max(S,Math.abs(m.axial_displacement_mm[0]));m.axial_strain.forEach((v,i)=>{observed[i]=Math.max(observed[i],Math.abs(v));});}
  if(!close(R,e.observed_max_lateral_displacement_bound_mm)||!close(A,e.observed_max_AP_displacement_bound_mm)||!close(S,e.observed_max_abs_inferior_displacement_mm)||R>p.max_lateral_displacement_mm+1e-6||A>p.max_AP_displacement_mm+1e-6||S>p.max_diaphragm_displacement_mm+1e-6||!observed.every((v,i)=>close(v,e.observed_max_abs_strain_by_slab[i])&&v<=limit[i]+1e-6))throw Error("Assumed boundary envelope exceeded");
  return true;
 }
 function validateNetworkEvidence(d,assets){
  const n=d.network_motion,names=["airway","artery","vein"],fields=["length_ratio","effective_area_ratio","rms_midpoint_displacement_mm","max_sample_midpoint_displacement_mm"],states=["REVIEW_PENDING","PARTIAL_REVIEW_PENDING","UNAVAILABLE","REJECTED"],nonnegative=x=>Number.isFinite(x)&&x>=0;
  const keys=(x,ks)=>x&&typeof x==="object"&&Object.keys(x).length===ks.length&&ks.every(k=>Object.hasOwn(x,k));
  const metric=x=>keys(x,fields)&&fields.every(k=>nonnegative(x[k]))&&x.length_ratio>0&&x.effective_area_ratio>0&&x.rms_midpoint_displacement_mm<=x.max_sample_midpoint_displacement_mm+1e-8;
  if(!n||n.profile!=="AR09-10/1"||n.geometry_only!==true||n.feedback_applied!==false||!keys(n.networks,names)||!(n.source_graph_sha256===null||typeof n.source_graph_sha256==="string"&&assets.some(a=>a.group==="anatomy"&&a.name==="atlas/network-graph.json"&&a.sha256===n.source_graph_sha256)))throw Error("Network motion evidence identity mismatch");
  const ready=[];for(const name of names){const q=n.networks[name];if(!q||!states.includes(q.state))throw Error("Invalid network motion state");
   if(!["REVIEW_PENDING","PARTIAL_REVIEW_PENDING"].includes(q.state)){if(q.frames!==undefined||typeof q.reason!=="string")throw Error("Unavailable network has motion data");continue;}
   ready.push(q.state);if(n.source_graph_sha256===null||!keys(q.lobes,lobes)||![q.sampled_edges,q.eligible_edges,q.source_edges,q.excluded_edges].every(Number.isInteger)||!(q.sampled_edges>0&&q.sampled_edges<=q.eligible_edges&&q.eligible_edges<=q.source_edges&&q.source_edges<=300000&&q.excluded_edges>=0&&q.eligible_edges+q.excluded_edges===q.source_edges)||!Array.isArray(q.frames)||q.frames.length!==d.last_cycle.frames.length)throw Error("Network sample/time budget mismatch");
   const coverage=Object.values(q.lobes);if(coverage.reduce((s,x)=>s+x.sampled_edges,0)!==q.sampled_edges||coverage.reduce((s,x)=>s+x.eligible_edges,0)!==q.eligible_edges)throw Error("Network sample counts mismatch");
   for(const v of coverage){if(![v.sampled_edges,v.eligible_edges].every(Number.isInteger)||v.sampled_edges<0||v.sampled_edges>Math.min(2048,v.eligible_edges)||!nonnegative(v.eligible_source_length_mm)||!nonnegative(v.sampled_source_length_mm)||v.sampled_source_length_mm>v.eligible_source_length_mm+1e-8||(v.sampled_edges===0)!==(v.eligible_edges===0)||(v.sampled_edges===0)!==(v.sampled_source_length_mm===0))throw Error("Invalid regional network sample");}
   for(const [i,row] of q.frames.entries()){if(row.time_s!==d.last_cycle.frames[i].time_s||!metric(row.total)||!keys(row.lobes,lobes)||!lobes.every(l=>q.lobes[l].sampled_edges?metric(row.lobes[l]):row.lobes[l]===null))throw Error("Invalid network motion frame");}
  }
  const state=ready.length===3&&ready.every(s=>s==="REVIEW_PENDING")?"REVIEW_PENDING":ready.length?"PARTIAL_REVIEW_PENDING":"UNAVAILABLE";if(n.state!==state)throw Error("Network motion state mismatch");return true;
 }
 function validateInterfaceEvidence(d){
  const q=d.interface_motion,cap=512,vox=1024,tol=2e-6,pairs=lobes.flatMap((a,i)=>lobes.slice(i+1).map((b,j)=>({k:a+":"+b,cross:i<2&&i+j+1>=2}))),keys=(x,ks)=>x&&typeof x==="object"&&Object.keys(x).length===ks.length&&ks.every(k=>Object.hasOwn(x,k)),count=x=>Number.isInteger(x)&&x>=0,finite=Number.isFinite,require=x=>{if(!x)throw Error("Invalid interface/deformation evidence");};
  require(q?.profile==="AR11-12/1"&&q.lobes_mask_sha256===d.lobes_mask_sha256&&q.geometry_only===true&&q.feedback_applied===false&&q.sliding_mechanics_solved===false&&q.slip_model==="DIFFERENTIAL_ISOTROPIC_TARGET_STRETCH/1"&&q.native_patch_fraction===.9&&q.face_cap_per_pair_axis===cap&&q.voxel_cap_per_lobe===vox&&q.probe_count===56&&keys(q.contacts,pairs.map(x=>x.k))&&keys(q.voxel_samples,lobes)&&keys(q.sampled_lobe_centroids_ras_mm,lobes)&&lobes.every(l=>Array.isArray(q.sampled_lobe_centroids_ras_mm[l])&&q.sampled_lobe_centroids_ras_mm[l].length===3&&q.sampled_lobe_centroids_ras_mm[l].every(finite))&&Array.isArray(q.frames)&&q.frames.length===d.last_cycle.frames.length);
  for(const l of lobes){const s=q.voxel_samples[l],n=d.source_geometry.voxel_counts[l];require(s.source_voxels===n&&s.fine===Math.min(n,vox)&&s.coarse===Math.ceil(s.fine/4));}
  for(const {k,cross} of pairs){const c=q.contacts[k],n=c.source_faces_by_axis;require(Array.isArray(n)&&n.length===3&&n.every(count)&&finite(c.source_area_mm2)&&c.source_area_mm2>=0&&n.some(x=>x>0)===(c.source_area_mm2>0)&&c.sampled_faces===n.reduce((a,x)=>a+Math.min(x,cap),0)&&c.state===(c.sampled_faces?(cross?"CROSS_LUNG_CONTACT_REVIEW":"LABEL_CONTACT_REVIEW_PENDING"):"NO_SOURCE_CONTACT"));}
  let worst=0;
  for(const [i,row] of q.frames.entries()){const f=d.last_cycle.frames[i],m=f.deformation,v=row.verification;require(row.time_s===f.time_s&&keys(row.interfaces,pairs.map(x=>x.k))&&keys(v?.lobes,lobes)&&[v.minimum_probe_jacobian,v.maximum_probe_jacobian,v.max_determinant_error,v.max_inverse_error_mm].every(finite)&&v.minimum_probe_jacobian>0&&v.minimum_probe_jacobian<=v.maximum_probe_jacobian&&v.minimum_probe_jacobian>=m.jacobian_min-tol&&v.maximum_probe_jacobian<=m.jacobian_max+tol&&v.max_determinant_error>=0&&v.max_determinant_error<=tol&&v.max_inverse_error_mm>=0&&v.max_inverse_error_mm<=tol);
   for(const [j,l] of lobes.entries()){const a=v.lobes[l];require([a.fine_fraction,a.coarse_fraction,a.sampling_delta_fraction,a.published_delta_fraction].every(finite)&&[a.fine_fraction,a.coarse_fraction].every(x=>x>=m.jacobian_min-1-tol&&x<=m.jacobian_max-1+tol)&&Math.abs(a.sampling_delta_fraction-Math.abs(a.fine_fraction-a.coarse_fraction))<1e-9&&Math.abs(a.published_delta_fraction-Math.abs(a.fine_fraction-m.achieved_voxel_center_volume_fraction[j]))<1e-9);worst=Math.max(worst,a.sampling_delta_fraction,a.published_delta_fraction);}
   for(const {k,cross} of pairs){const a=row.interfaces[k],n=q.contacts[k].sampled_faces;if(!n){require(a===null);continue;}require(a&&[a.mapped_area_ratio,a.rms_marker_slip_mm,a.max_sample_marker_slip_mm].every(finite)&&a.mapped_area_ratio>0&&a.rms_marker_slip_mm>=0&&a.rms_marker_slip_mm<=a.max_sample_marker_slip_mm+1e-8&&[a.clipped_samples,a.directional_samples].every(x=>count(x)&&x<=n)&&a.clipped_samples<=a.directional_samples&&(!cross||(a.max_sample_marker_slip_mm===0&&a.clipped_samples===0)));}
  }
  require(q.state===(worst>.02?"SAMPLING_REVIEW_REQUIRED":"WITHIN_DESCRIPTIVE_TOLERANCE"));return true;
 }
 // Display-only interpolation: never interpolate the numerical tables or mutate a frame.
 function interpolateMotion(a,b,t){
  if(t<=0||a===b)return a;if(t>=1)return b;
  const mix=(x,y)=>x+(y-x)*t;
  return {axial_displacement_mm:a.axial_displacement_mm.map((x,i)=>mix(x,b.axial_displacement_mm[i])),transverse_R_amplitude:mix(a.transverse_R_amplitude,b.transverse_R_amplitude),transverse_A_amplitude:mix(a.transverse_A_amplitude,b.transverse_A_amplitude)};
 }
 const cameraViews=Object.freeze({anterior:[0,0],posterior:[Math.PI,0],right:[Math.PI/2,0],left:[-Math.PI/2,0],superior:[0,-Math.PI/2],inferior:[0,Math.PI/2]});
 const networkNames=["airway","artery","vein"],networkColors={airway:[.94,.88,.72],artery:[.30,.65,.95],vein:[.94,.37,.38]};
 function contextLayers(data,atlas,quality,parsed){
  const same=(a,b)=>Array.isArray(a)&&Array.isArray(b)&&a.length===4&&b.length===4&&a.every((r,i)=>Array.isArray(r)&&r.length===4&&r.every((v,j)=>Number.isFinite(v)&&Math.abs(v-b[i][j])<1e-8));
  if(atlas?.schema!=="pulmo.computational-atlas/1"||atlas.ct_sha256!==data.ct_sha256||atlas.clinical_navigation_allowed!==false||quality?.schema!=="pulmo.atlas-surfaces/1"||quality.ct_sha256!==data.ct_sha256||quality.clinical_navigation_allowed!==false||quality.glb!=="atlas.glb"||quality.glb_units!=="m"||!same(quality.model_from_ras_mm,data.source_geometry.model_from_ras_mm)||!same(quality.ras_from_model,data.source_geometry.ras_from_model)||quality.triangles!==parsed.triangles)throw Error("Context atlas frame or identity mismatch");
  const layers=parsed.layers.filter(l=>networkNames.includes(l.name));
  if(!layers.length)throw Error("No source airway or vascular surfaces published");
  // Original R4 native audits predate the R5 source_voxels field. The producer
  // recorded exact mask_volume_mm3 = count_nonzero(mask) * abs(det(affine)).
  // Accept that evidence only for the published native profile, with matching
  // layer source digest and a positive integral count on the recorded CT grid.
  function legacyCount(q,s,l){
   const a=atlas.voxel_to_ras_mm,p=atlas.profile,stage=atlas.stages?.["R4.6"]?.layers?.[l.name];
   const paths={airway:"airway.nii.gz",artery:"atlas/artery-mask.nii.gz",vein:"atlas/vein-mask.nii.gz"};
   if(p?.version!=="R4.3-R4.6/1"||p.surface!=="native-lewiner-0.5"||q.method!=="Native Lewiner 0.5; zero padding; no smoothing or repair"||q.review!=="PENDING"||stage?.state!=="SURFACE_REVIEW_PENDING"||s?.state!=="AVAILABLE"||s.path!==paths[l.name]||!(/^[a-f0-9]{64}$/.test(s.sha256||""))||q.source_mask_sha256!==s.sha256||!Array.isArray(a)||a.length!==4||!a.every(r=>finite(r,4))||!Number.isFinite(q.mask_volume_mm3)||q.mask_volume_mm3<=0)return false;
   const [[x,y,z],[u,v,w],[p0,b,t]]=a,voxel=Math.abs(x*(v*t-w*b)-y*(u*t-w*p0)+z*(u*b-v*p0));
   if(!Number.isFinite(voxel)||voxel<=0)return false;
   const count=q.mask_volume_mm3/voxel,n=Math.round(count);
   return Number.isSafeInteger(n)&&n>0&&Math.abs(count-n)<=Math.max(1e-7,n*1e-12);
  }
  for(const l of layers){
   const q=quality.layers?.[l.name],s=atlas.sources?.[l.name];
   const fail=reason=>{throw Error("Context layer audit mismatch: "+l.name+" ("+reason+")");};
   if(!q||q.state!=="SURFACE_REVIEW_PENDING")fail("missing or non-reviewable surface audit");
   if(q.faces!==l.idx.length/3)fail("triangle count");
   if((s!==undefined&&(s.state!=="AVAILABLE"||typeof s.sha256!=="string"||q.source_mask_sha256!==s.sha256))||(!s&&q.source_mask_sha256!==undefined))fail("source mask identity");
   if(Object.hasOwn(q,"source_voxels")?(!Number.isSafeInteger(q.source_voxels)||q.source_voxels<=0):!legacyCount(q,s,l))fail("source voxel evidence");
  }
  return layers;
 }
 function create(canvas,parsed,data){
  const layers=lobes.map(l=>parsed.layers.find(q=>q.name===l));if(layers.some(q=>!q))throw Error("All five native lobar surfaces required");
  const gl=canvas.getContext("webgl2",{alpha:false,antialias:true});if(!gl)throw Error("WebGL2 required for deforming the native surfaces");
  const check=(v,m)=>{if(!v)throw Error(m);};
  function shader(type,src){const s=gl.createShader(type);gl.shaderSource(s,src);gl.compileShader(s);if(!gl.getShaderParameter(s,gl.COMPILE_STATUS)){const msg=gl.getShaderInfoLog(s);gl.deleteShader(s);throw Error("Coupled motion shader: "+msg);}return s;}
  const vs=shader(gl.VERTEX_SHADER,`#version 300 es
   precision highp float;in vec3 p;in vec3 n;uniform float knots[13];uniform float u[13];uniform float s0;uniform vec2 amp;uniform vec2 pivot;uniform vec3 center;uniform vec3 view;uniform vec2 aspect;uniform vec2 pan;uniform float depthScale;out vec3 normal;out vec3 source;out vec2 field;
   vec3 rot(vec3 a){float c=cos(view.x),s=sin(view.x),t=cos(view.y),w=sin(view.y);vec3 b=vec3(c*a.x+s*a.z,a.y,-s*a.x+c*a.z);return vec3(b.x,t*b.y-w*b.z,w*b.y+t*b.z);}
   void main(){float z=p.y*1000.+s0;int j=0;for(int i=0;i<11;i++){if(z>knots[i+1])j=i+1;}float ds=knots[j+1]-knots[j];float alpha=clamp((z-knots[j])/ds,0.,1.);float dz=mix(u[j],u[j+1],alpha);float span=knots[12]-knots[0],t=clamp((knots[12]-z)/span,0.,1.);vec2 sc=1.+amp*t;bool within=z>=knots[0]&&z<=knots[12];float sy=within?1.+(u[j+1]-u[j])/ds:1.;vec2 shear=within?-(p.xz-pivot)*amp*1000./span:vec2(0.);
   vec3 q=vec3(pivot.x+(p.x-pivot.x)*sc.x,p.y+dz*.001,pivot.y+(p.z-pivot.y)*sc.y);vec3 nn=vec3(n.x/sc.x,(n.y-shear.x*n.x/sc.x-shear.y*n.z/sc.y)/sy,n.z/sc.y);
   field=vec2(length(q-p)*1000.,sc.x*sc.y*sy-1.);source=p;normal=rot(nn);q=rot(q-center);gl_Position=vec4(q.xy*view.z*aspect+pan,q.z*depthScale,1.);}
  `);
  const fs=shader(gl.FRAGMENT_SHADER,`#version 300 es
   precision highp float;in vec3 normal;in vec3 source;in vec2 field;uniform vec2 fieldScale;uniform vec3 color;uniform int style;uniform bool cutaway;uniform float cutZ;uniform float opacity;out vec4 outColor;
   void main(){if(cutaway&&source.z<cutZ)discard;if(style==3){outColor=vec4(color,opacity);return;}
   vec3 n=normalize(normal);if(n.z>0.)n=-n;vec3 light=normalize(vec3(-.48,.68,-.8)),fill=normalize(vec3(.7,.12,-.7)),halfV=normalize(light+vec3(0.,0.,-1.));
   float key=max(0.,dot(n,light)),bounce=max(0.,dot(n,fill)),hemi=.5+.5*n.y,rim=pow(1.-abs(n.z),2.5),spec=pow(max(0.,dot(n,halfV)),style==0?38.:24.);
   // Broad soft illumination and restrained, non-diagnostic color variation in source coordinates.
   float variation=1.;
   vec3 tint=color;
   if(style==4){float a=clamp(field.x/fieldScale.x,0.,1.);tint=mix(vec3(.15,.23,.36),vec3(.99,.74,.24),a);}
   if(style==5){float a=clamp(field.y/fieldScale.y,-1.,1.);tint=mix(vec3(.76,.80,.83),a<0.?vec3(.24,.54,.91):vec3(.95,.48,.21),abs(a));}
   vec3 base=pow(tint,vec3(2.2));vec3 linear=base*(.25+.64*key+.18*bounce+.12*hemi);
   if(style==0){linear*=variation;linear+=vec3(.047,.018,.012)*rim+vec3(.055,.042,.035)*spec;}
   else{linear+=vec3(.035,.044,.052)*rim+vec3(.045)*spec;}
   outColor=vec4(pow(clamp(linear,0.,1.),vec3(1./2.2)),opacity);}
  `);
  const pro=gl.createProgram();gl.attachShader(pro,vs);gl.attachShader(pro,fs);gl.linkProgram(pro);gl.deleteShader(vs);gl.deleteShader(fs);check(gl.getProgramParameter(pro,gl.LINK_STATUS),"Coupled motion shader link failed");
  const loc=Object.fromEntries(["knots[0]","u[0]","s0","amp","pivot","center","view","aspect","pan","depthScale","color","style","cutaway","cutZ","opacity","fieldScale"].map(n=>[n,gl.getUniformLocation(pro,n)])),pLoc=gl.getAttribLocation(pro,"p"),nLoc=gl.getAttribLocation(pro,"n");
  function upload(l){const b=[];try{for(const [i,v] of [l.pos,l.nor,l.idx].entries()){const target=i===2?gl.ELEMENT_ARRAY_BUFFER:gl.ARRAY_BUFFER,buf=gl.createBuffer();check(buf,"GPU buffer allocation error");b.push(buf);gl.bindBuffer(target,buf);gl.bufferData(target,v,gl.STATIC_DRAW);check(gl.getError()===gl.NO_ERROR,"GPU memory budget");}return {l,b};}catch(e){b.forEach(x=>gl.deleteBuffer(x));throw e;}}
  const gpu=[];let network=[],disposed=false;
  try{for(const l of layers)gpu.push(upload(l));}catch(e){for(const x of gpu)x.b.forEach(b=>gl.deleteBuffer(b));gl.deleteProgram(pro);throw e;}
  const g=data.source_geometry,m=g.model_from_ras_mm,r=g.ras_from_model,pivot=[g.transverse_pivot_RA_mm[0]*.001+m[0][3],-g.transverse_pivot_RA_mm[1]*.001+m[2][3]];
  const fields=globalThis.PulmoLivingMechanics?.motionBounds(data)||{displacement:Math.hypot(data.parameters.boundary.max_radial_wall_displacement_mm,data.parameters.boundary.max_diaphragm_displacement_mm),expansion:1};
  const margin=.001*fields.displacement;
  function fitLayers(ls,center=null){
   if(!center){const low=[Infinity,Infinity,Infinity],high=[-Infinity,-Infinity,-Infinity];
    for(const l of ls)for(let i=0;i<l.pos.length;i++) {const k=i%3;low[k]=Math.min(low[k],l.pos[i]);high[k]=Math.max(high[k],l.pos[i]);}
    center=low.map((v,k)=>(v+high[k])/2);
   }
   let radius=.001;for(const l of ls){const p=l.pos;for(let i=0;i<p.length;i+=3)radius=Math.max(radius,Math.hypot(p[i]-center[0],p[i+1]-center[1],p[i+2]-center[2]));}
   return {center,radius:radius+margin};
  }
  const fits={lungs:fitLayers(layers)};
  const zero=Array(13).fill(0);
  function motion(d,baseline){gl.uniform1fv(loc["u[0]"],baseline?zero:d.axial_displacement_mm);gl.uniform2f(loc.amp,baseline?0:d.transverse_R_amplitude,baseline?0:d.transverse_A_amplitude);}
  function normalBuffer(x,soft){if(!soft||!globalThis.PulmoAnatomyFidelity)return x.b[1];if(x.softChecked)return x.soft||x.b[1];x.softChecked=true;let b=null;try{const f=PulmoAnatomyFidelity.softNormals(x.l);if(f?.audit.changed){b=gl.createBuffer();if(b){gl.bindBuffer(gl.ARRAY_BUFFER,b);gl.bufferData(gl.ARRAY_BUFFER,f.normals,gl.STATIC_DRAW);if(gl.getError()===gl.NO_ERROR){x.soft=b;return b;}gl.deleteBuffer(b);b=null;}}}catch{if(b)gl.deleteBuffer(b);}return x.b[1];}
  function vertexArray(x,soft){const n=normalBuffer(x,soft),key=n===x.b[1]?"nativeVao":"softVao";if(x[key])return x[key];const vao=gl.createVertexArray();check(vao,"GPU vertex array unavailable");gl.bindVertexArray(vao);gl.bindBuffer(gl.ARRAY_BUFFER,x.b[0]);gl.enableVertexAttribArray(pLoc);gl.vertexAttribPointer(pLoc,3,gl.FLOAT,false,0,0);gl.bindBuffer(gl.ARRAY_BUFFER,n);gl.enableVertexAttribArray(nLoc);gl.vertexAttribPointer(nLoc,3,gl.FLOAT,false,0,0);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,x.b[2]);x[key]=vao;return vao;}
  function draw(x,color,style,cut=false,mode=gl.TRIANGLES,opacity=1,soft=false){gl.uniform1f(loc.opacity,opacity);gl.uniform3fv(loc.color,color);gl.uniform1i(loc.style,style);gl.uniform1i(loc.cutaway,cut?1:0);gl.bindVertexArray(vertexArray(x,soft));gl.drawElements(mode,x.l.idx.length,gl.UNSIGNED_INT,0);}
  // Actual acquisition-frame extents; no generated diaphragm/chest-wall surface.
  const y=(g.knots_superior_mm[0]-r[2][3])*.001,top=(g.knots_superior_mm.at(-1)-r[2][3])*.001,spanX=g.acquisition_half_extent_RA_mm[0]*.001,spanZ=g.acquisition_half_extent_RA_mm[1]*.001;
  const guide=upload({name:"source-envelope-guide",pos:new Float32Array([pivot[0]-spanX,y,pivot[1]-spanZ,pivot[0]+spanX,y,pivot[1]-spanZ,pivot[0]+spanX,y,pivot[1]+spanZ,pivot[0]-spanX,y,pivot[1]+spanZ,pivot[0]-spanX,top,pivot[1]-spanZ,pivot[0]+spanX,top,pivot[1]-spanZ,pivot[0]+spanX,top,pivot[1]+spanZ,pivot[0]-spanX,top,pivot[1]+spanZ]),nor:new Float32Array(Array.from({length:8},()=>[0,1,0]).flat()),idx:new Uint32Array([0,1,1,2,2,3,3,0,4,5,5,6,6,7,7,4,0,4,1,5,2,6,3,7])});
  fits.guide=fitLayers([...layers,guide.l]);
  function setContext(ls){if(disposed)throw Error("Result closed");if(network.length)return network.map(x=>x.l.name);const next=[];try{for(const l of ls)next.push(upload(l));}catch(e){next.forEach(x=>x.b.forEach(b=>gl.deleteBuffer(b)));throw e;}network=next;fits.cutaway=fitLayers([...layers,...ls]);fits.cutawayGuide=fitLayers([...layers,...ls,guide.l]);fits.networks=fitLayers(ls);for(const l of ls)fits[l.name]=fitLayers([l]);return network.map(x=>x.l.name);}
  function resize(cap=1440){
   const width=canvas.clientWidth,height=canvas.clientHeight;if(disposed||width<1||height<1)return;
   const scale=Math.min(globalThis.devicePixelRatio||1,cap/width,cap/height),w=Math.max(1,Math.round(width*scale)),h=Math.max(1,Math.round(height*scale));
   if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h;}
  }
  function paint(frame,l,yaw,pitch,zoom,baseline=false,material="tissue",options={}){
   if(disposed||gl.isContextLost())return;const w=canvas.width,h=canvas.height;
   const scene=options.scene||"lungs",context=scene!=="lungs"&&scene!=="unavailable",bounds=(options.guide&&scene==="lungs"?fits.guide:options.guide&&scene==="cutaway"?fits.cutawayGuide:null)||fits[scene]||fits.lungs,fit=bounds.radius,pan=options.pan||[0,0],drawn=[];
   const d=options.motion||frame.deformation;
   gl.viewport(0,0,w,h);gl.clearColor(.055,.078,.105,1);gl.depthMask(true);gl.disable(gl.BLEND);gl.disable(gl.SCISSOR_TEST);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);gl.enable(gl.DEPTH_TEST);gl.disable(gl.CULL_FACE);gl.useProgram(pro);
   gl.uniform1fv(loc["knots[0]"],g.knots_superior_mm);gl.uniform1f(loc.s0,r[2][3]);gl.uniform2fv(loc.pivot,pivot);gl.uniform3fv(loc.center,bounds.center);gl.uniform3f(loc.view,yaw,pitch,.95*zoom/fit);gl.uniform2fv(loc.pan,pan);gl.uniform1f(loc.depthScale,.80/fit);gl.uniform1f(loc.cutZ,parsed.center[2]);gl.uniform2f(loc.fieldScale,Math.max(.001,fields.displacement),Math.max(.001,fields.expansion));
   function pass(x0,width,fixed,record){
    gl.viewport(x0,0,width,h);gl.uniform2f(loc.aspect,Math.min(1,h/width),Math.min(1,width/h));motion(d,fixed);
    if(scene==="cutaway"){gl.enable(gl.BLEND);gl.blendFunc(gl.SRC_ALPHA,gl.ONE_MINUS_SRC_ALPHA);gl.depthMask(false);gl.enable(gl.CULL_FACE);gl.cullFace(gl.BACK);}
    if(scene==="lungs"||scene==="cutaway")for(const [i,x] of gpu.entries()){if(l>=0&&l!==i)continue;const style=material==="displacement"?4:material==="expansion"?5:["tissue","native-tissue"].includes(material)?0:1;draw(x,options.physiologyColors?(fixed?[.72,.76,.78]:options.physiologyColors[i]):material==="lobes"?palette[i]:material==="clay"?[.72,.76,.78]:tissue[i],style,scene==="cutaway",gl.TRIANGLES,scene==="cutaway"?.20:1,material==="tissue"&&!options.physiologyColors);if(record)drawn.push(x.l.name);}
    gl.depthMask(true);gl.disable(gl.BLEND);gl.disable(gl.CULL_FACE);
    if(context){motion(d,fixed||options.networkMotion==="source");for(const x of network)if(scene==="cutaway"||scene==="networks"||scene===x.l.name){draw(x,networkColors[x.l.name],2);if(record)drawn.push(x.l.name);}}
    if(options.guide&&(scene==="lungs"||scene==="cutaway")){gl.disable(gl.DEPTH_TEST);motion(d,true);draw(guide,[.45,.57,.65],3,false,gl.LINES);if(!fixed){motion(d,false);draw(guide,[.35,.86,.92],3,false,gl.LINES);}gl.enable(gl.DEPTH_TEST);}
   }
   const compare=!!options.compare&&!baseline&&w>=4;
   if(compare){const half=Math.floor(w/2);pass(0,half,true,false);pass(half,w-half,false,true);gl.enable(gl.SCISSOR_TEST);gl.scissor(half-1,0,2,h);gl.clearColor(.24,.34,.40,1);gl.clear(gl.COLOR_BUFFER_BIT);gl.disable(gl.SCISSOR_TEST);}else pass(0,w,baseline,true);
   gl.bindVertexArray(null);
   canvas.dataset.sourceComparison=compare?"split":"off";
   canvas.dataset.renderScene=scene;canvas.dataset.renderLayers=drawn.join(",");canvas.dataset.renderMaterial=material;canvas.dataset.renderNetworkMotion=context?(baseline||options.networkMotion==="source"?"source":"coupled"):"hidden";
  }
  function clear(){if(disposed)return;disposed=true;for(const x of [...gpu,...network,guide]){for(const b of x.b)gl.deleteBuffer(b);if(x.soft)gl.deleteBuffer(x.soft);if(x.nativeVao)gl.deleteVertexArray(x.nativeVao);if(x.softVao)gl.deleteVertexArray(x.softVao);}gl.deleteProgram(pro);}
  resize();return {paint,resize,clear,setContext};
 }
 return {mapPoint,validate,displayArtifacts,validateDisplayQuality,validateBoundaryEvidence,validateNetworkEvidence,validateInterfaceEvidence,interpolateMotion,cameraViews,contextLayers,create};
});
