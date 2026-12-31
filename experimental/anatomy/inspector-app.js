/* PulmoSIMU A1 — source-linked anatomic inspection. Local-only uploads.
 * No patient study bytes are uploaded or persisted. No inferred bronchi,
 * disease labels, fissures or geometry-linked physiological claims.
 */
(function(){
'use strict';
const $=id=>document.getElementById(id);
const state={volume:null,qa:null,structureQA:null,qaSha:null,gltf:null,model:null,meshNames:[],ctSha:null,meshSha:null,cross:[256,256,75],surfaceOpacity:1,
  window:'lung',clip:false,clipping:[],fileNames:[],numSlices:0,reviewMarks:[],metric:{a:null,b:null}};
let seg=null,segManifest=null,segBytes=null,segDigest=null,segEpoch=0,pendingSegDigest=null;
const segLabels=window.PulmoSegmentation.labelBook();
let routeGraph=null,routeStart=null,routeTarget=null,route=null,routeEpoch=0;
let twinFixtureVolume=null,twinFixtureBytes=null;
let movingVolume=null,movingStudy=null,motionManifest=null,motionBytes=null,motionDigest=null,motion=null,motionEpoch=0;
let rodResult=null,rodEpoch=0;
let shaftResult=null,shaftMovingSeg=null,shaftManifest=null,shaftBytes=null,shaftDigest=null,shaftEpoch=0;
let physicalOptical=null,acousticFrame=null;
let opticFrame=null,opticPoints=null,opticReference=null,opticEpoch=0,opticRefEpoch=0;
let intelEpoch=0,intelBusy=false,intelResult=null,intelReference=null,intelVideoURL=null,intelVideoSha=null,intelVideoEpoch=0;
const scientificView=window.PulmoScientificView;
let fidelityReport=null,fidelityEpoch=0;
function renderFidelity(){
 const status=$('fidelity-status'),detail=$('fidelity-detail');if(!status)return;
 if(!fidelityReport){status.textContent='No fidelity report';detail.textContent='Load the exact CT and mask before importing offline evidence.';return;}
 try{const q=window.PulmoAnatomyFidelity.inspect(fidelityReport,currentStudy(),seg);status.textContent='Source-linked report · '+(q.meshLinked?'GLB linked':'GLB not linked')+' · unreviewed';
 detail.textContent=['6-connected components: '+q.componentCount+' · largest '+(q.largestFraction*100).toFixed(2)+'%','Mask volume '+q.volumeMl.toFixed(2)+' mL','Surface '+q.triangles.toLocaleString()+' triangles · '+q.surfaceAreaMm2.toFixed(1)+' mm²','Boundary / nonmanifold edges '+q.boundaryEdges+' / '+q.nonmanifoldEdges,'Source FOV contact: '+(q.fovBoundary.join(', ')||'none reported'),'Upper airway: '+q.upperState.replaceAll('_',' '),...q.sections.map((s,i)=>'Section '+(i+1)+' @ '+s.center.join(',')+': '+(s.truncated?'truncated / no diameter':s.area.toFixed(2)+' mm² · area-equivalent Ø '+s.diameter.toFixed(2)+' mm')),'Reported values not independently recomputed; anatomical labels and clinical navigation remain unverified.'].join('\n');
 }catch(e){status.textContent='Report not bound';detail.textContent=e.message;}
}
$('fidelity-file').addEventListener('change',async e=>{const file=e.target.files?.[0];e.target.value='';if(!file)return;const epoch=++fidelityEpoch;try{if(file.size>256*1024)throw Error('Report exceeds 256 KiB');const report=JSON.parse(await file.text());if(epoch!==fidelityEpoch)return;window.PulmoAnatomyFidelity.inspect(report,currentStudy(),seg);fidelityReport=report;renderFidelity();}catch(err){if(epoch===fidelityEpoch){fidelityReport=null;$('fidelity-status').textContent='Rejected';$('fidelity-detail').textContent=err.message;}}});

let displayedRouteIndex=null,scientificQueued=false,scientificFrame=null,scientificVolume=null,scientificShaft=null,scientificShaftVox=null,scientificRod=null,scientificRodVox=null;
function scheduleScientific(){if(scientificQueued)return;scientificQueued=true;requestAnimationFrame(()=>{scientificQueued=false;renderScientific();});}
function renderScientific(){
 const status=$('ui-layer-status');if(!state.volume){status.textContent='No source loaded';return;}
 if(scientificVolume!==state.volume){scientificVolume=state.volume;scientificFrame=null;scientificShaft=null;scientificShaftVox=null;scientificRod=null;scientificRodVox=null;try{if(state.volume.spatialUnit===2)scientificFrame=window.PulmoStudy.frame(state.volume.affine,state.volume.dims);}catch{}}
 const inv=scientificFrame?.ras_mm_to_voxel;
 const maskMetrics=seg?.metrics();
 const validRoute=route&&route.ct_sha256===state.ctSha&&route.mask_sha256===segDigest&&maskMetrics?.added===0&&maskMetrics?.removed===0?route:null;
 const validShaft=shaftResult&&validRoute&&shaftResult.phase===0&&shaftResult.active_ct_sha256===state.ctSha&&shaftResult.active_mask_sha256===segDigest?shaftResult:null;
 if(scientificShaft!==validShaft){scientificShaft=validShaft;scientificShaftVox=validShaft&&inv?validShaft.points_ras_mm.map(p=>scientificView.affine(inv,p)):null;}
 const validRod=rodResult&&validRoute&&rodResult.ct_sha256===state.ctSha&&rodResult.mask_sha256===segDigest&&rodResult.route_root_node===validRoute.root_node&&rodResult.route_target_node===validRoute.target_node&&rodResult.assumptions?.diameter_mm===validRoute.diameter_mm?rodResult:null;
 if(scientificRod!==validRod){scientificRod=validRod;scientificRodVox=validRod&&inv?validRod.points_ras_mm.map(p=>scientificView.affine(inv,p)):null;}
 const routePoint=scientificView.routePosition(validRoute,Number($('route-step').value),state.cross);
 const mode=$('ui-layer-field').value,phase=Number($('motion-phase').value);
 let count=0;
 for(const plane of ['axial','coronal','sagittal']){const base=$('mpr-'+plane),cv=$('layer-'+plane);if(cv.width!==base.width)cv.width=base.width;if(cv.height!==base.height)cv.height=base.height;
 const result=scientificView.draw(cv,{plane,volume:state.volume,cross:state.cross,route:validRoute?.points_voxel,routePoint:routePoint?.point,shaft:scientificShaftVox,rod:scientificRodVox,field:motion,phase,inverse:inv,mode,scale:$('ui-layer-scale').checked&&!!inv,routeVisible:$('ui-layer-route').checked,shaftVisible:$('ui-layer-shaft').checked,rodVisible:$('ui-layer-rod').checked});count+=result.samples;}
 const parts=['Source voxel slabs'];if(validRoute&&$('ui-layer-route').checked)parts.push('Route');if(validShaft&&$('ui-layer-shaft').checked)parts.push('Inspiration shaft');else if(shaftResult?.phase===1&&$('ui-layer-shaft').checked)parts.push('Expiration shaft excluded');if(validRod&&$('ui-layer-rod').checked)parts.push('Nonlinear response · inspiration');if(mode!=='off')parts.push(motion?count+' valid field samples · '+Math.round(phase*100)+'% · '+(mode==='vectors'?'projected, length capped':'J <1 blue / >1 amber'):'No bound field');status.textContent=parts.join(' · ');
}
for(const id of ['ui-layer-route','ui-layer-shaft','ui-layer-rod','ui-layer-field','ui-layer-scale'])$(id).addEventListener('change',scheduleScientific);
$('ui-layer-mask').checked=$('seg-overlay').checked;
$('ui-layer-mask').addEventListener('change',()=>{$('seg-overlay').checked=$('ui-layer-mask').checked;renderSlices();});
$('seg-overlay').addEventListener('change',()=>{$('ui-layer-mask').checked=$('seg-overlay').checked;});
const huWindows={lung:[-600,1500],mediastinum:[40,400],bone:[350,1700]};
const THREE=window.THREE;
const has3d=Boolean(THREE&&THREE.GLTFLoader&&THREE.OrbitControls);
function setMessage(text,kind='note'){
  const node=$('status-text');node.textContent=text;node.dataset.state=kind;
}
function short(n){return Number(n).toFixed(2)}
function escapeHtml(text){return String(text).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));}
const fileLabels=['glb','nii','json'];
// Known A1 mesh needs anatomical review. Earlier A2 wrongly inverted RAS X; preserve fail-closed safety until independently reviewed.
// This fingerprint also catches the older private manifest which predates A2.
const A2_FLAGGED_GLBSHA='5e4457003b45f9d7f78e87239f935c4299e4c3b947a9a3ffda0e273216228a0f';
function a2LateralityConflict(){
  return state.meshSha===A2_FLAGGED_GLBSHA ||
    state.qa?.mesh_sha256===A2_FLAGGED_GLBSHA ||
    state.qa?.quality_gates?.laterality_labels==='FAIL_A2_SOURCE_RAS_CONFLICT';
}
const a2Warning='A2 GEOMETRY REVIEW REQUIRED: earlier label-swap audit used the WRONG RAS sign. In NIfTI RAS +X is patient RIGHT. Existing right mesh has 14.8% of surface area crossing into the opposite hemisphere; left mesh 1.05%. Labels are NOT proven reversed. Independent CT segmentation review required; bronchoscopy and clinical coupling remain blocked.';
const A2_CANDIDATE_SHA='8f8bea9a95fc21a44ca10244c91c249d2836539bf119973bcb18c614c9886d2f';
function a2CandidateReviewPending(){
 return state.meshSha===A2_CANDIDATE_SHA ||
   state.qa?.mesh_sha256===A2_CANDIDATE_SHA ||
   state.qa?.quality_gates?.laterality_labels==='CANDIDATE_CORRECTED_RAS_INDEPENDENT_REVIEW_PENDING';
}
const a2CandidateWarning='A2 CANDIDATE INVALID: old GLB was relabelled using a sign-inverted RAS convention (+X was incorrectly called LEFT). Do NOT treat its left/right labels as correct, or publish this candidate. Historical voxel overlap 16.3 mL; use the newer A2.1 airspace QA instead. CT-linked bronchoscopy remains BLOCKED.';
function updateResearchGates(){
  if(!window.PulmoSourceAnatomyGate?.assess)return;
  const status=window.PulmoSourceAnatomyGate.assess({
    manifest:state.qa,ctSha:state.ctSha,meshSha:state.meshSha,
    structureQA:state.structureQA
  });
  $('source-gates').textContent=status.researchStageStatus.map(s=>
    s.id+' / '+s.name+' — '+s.status.replaceAll('_',' ')
  ).join('\n')+
  '\nClinical anatomy validated: NO · CT-specific bronchoscopy: '+status.CTLinkedBronchoscopyStatus;
}
function applyQa(){
  $('source-state').textContent=a2LateralityConflict()
    ?'A2 CT GEOMETRY · REVIEW REQUIRED'
    :a2CandidateReviewPending()?'A2 CANDIDATE · INVALID RAS LABELS'
    :state.qa?String(state.qa.validation||'UNVALIDATED').replaceAll('_',' '):'No manifest loaded';
  if(state.qa){
    $('source-shape').textContent=(state.qa.source_shape_vox||[]).join(' × ')||'—';
    $('source-spacing').textContent=(state.qa.spacing_mm||[]).map(x=>Number(x).toFixed(3)).join(' / ')+' mm';
    $('volume-stats').textContent=Object.entries(state.qa.structures||{}).map(([side,s])=>
      side+' '+(s.airspace_volume_l_approx||'—')+' L').join(' · ')||'No volume summary';
    $('qa-details').textContent=(a2LateralityConflict()?[a2Warning]:
      a2CandidateReviewPending()?[a2CandidateWarning]:[])
      .concat(state.qa.research_flags||state.qa.known_limitations||state.qa.review_notes||[]).join('\n• ');
  }else{
    $('source-shape').textContent='—';$('source-spacing').textContent='—';
    $('volume-stats').textContent='No source QA loaded';
    $('qa-details').textContent=a2LateralityConflict()?a2Warning:
      a2CandidateReviewPending()?a2CandidateWarning:
      'No segmentation review or source registration has been established.';
  }
  validate();updateResearchGates();
}
function validate(){
  const status=state.volume&&state.qa?window.PulmoNiftiSource.matchQA(state.volume,state.qa):null;
  const ctHashOK=Boolean(state.qa&&state.ctSha&&state.qa.source_sha256===state.ctSha);
  const meshHashOK=Boolean(state.qa&&state.meshSha&&state.qa.mesh_sha256===state.meshSha);
  const aligned=Boolean(status?.valid&&ctHashOK&&meshHashOK&&state.qa?.model_from_ras_mm&&state.model);
  $('registration').textContent=!status?'Awaiting NIfTI + manifest':!status.valid?'Mismatch · '+status.reason:
    !ctHashOK?'CT SHA-256 not verified':!meshHashOK?'GLB SHA-256 not verified':
    a2LateralityConflict()
      ?'File hashes matched · A2 geometry needs expert review · UNVALIDATED'
      :a2CandidateReviewPending()
      ?'Exact files aligned · INVALID old A2 RAS-relabelled candidate · do not use'
      :'Exact study files and header matched · tissue segmentation UNVALIDATED';
  $('registration').dataset.state=a2LateralityConflict()?'error':
    a2CandidateReviewPending()?'pending':aligned?'valid':status?'error':'pending';
  const enabled=aligned;
  $('clip-toggle').disabled=!enabled;
  $('cross-3d').disabled=!enabled;
  $('section-plane').disabled=!enabled;
  if(!enabled){state.clip=false;$('clip-toggle').checked=false;}
  updateMarker();applyClipping();updateResearchGates();renderReviewStatus();renderStudy();renderFidelity();
}
let scene=null,renderer=null,camera=null,orbit=null,modelGroup=null,marker=null,
  sourceSection=null,sourceSectionKey=null,workLight=null,originalMaterials=[],localBranchPaths=null,physiologySurface=null;
function disposeSourceSection(){
  if(sourceSection){sourceSection.dispose();sourceSection=null;}
  sourceSectionKey=null;
}
function start3d(){
  if(!has3d){setMessage('3D libraries could not load. The CT slice viewer remains available.','error');return;}
  renderer=new THREE.WebGLRenderer({canvas:$('three-canvas'),antialias:true,alpha:false,powerPreference:'high-performance'});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio||1,1.75));
  renderer.setClearColor(0x111318,1);
  renderer.outputEncoding=THREE.sRGBEncoding;
  if(THREE.ACESFilmicToneMapping!==undefined){renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=1;}
  renderer.localClippingEnabled=true;
  scene=new THREE.Scene();
  camera=new THREE.PerspectiveCamera(38,1,.001,20);camera.position.set(.30,.20,.58);
  orbit=new THREE.OrbitControls(camera,renderer.domElement);
  orbit.enableDamping=true;orbit.dampingFactor=.085;orbit.enablePan=true;
  orbit.minDistance=.1;orbit.maxDistance=2.5;
  scene.add(new THREE.HemisphereLight(0xe7e9ef,0x3a3a40,.55));
  const key=new THREE.DirectionalLight(0xfff6ed,1.05);key.position.set(-.2,.5,.7);scene.add(key);
  const rim=new THREE.DirectionalLight(0x9cacc3,.42);rim.position.set(.4,.2,-.5);scene.add(rim);
  modelGroup=new THREE.Group();scene.add(modelGroup);
  marker=new THREE.Group();const core=new THREE.Mesh(new THREE.SphereGeometry(.0035,16,12),
    new THREE.MeshBasicMaterial({color:0xe4c08d,depthTest:false}));marker.add(core);
  for(const axis of [new THREE.Vector3(1,0,0),new THREE.Vector3(0,1,0),new THREE.Vector3(0,0,1)]){
    const ends=[axis.clone().multiplyScalar(-.018),axis.clone().multiplyScalar(.018)];
    const g=new THREE.BufferGeometry().setFromPoints(ends);
    const l=new THREE.Line(g,new THREE.LineBasicMaterial({color:0xe4c08d,depthTest:false}));l.renderOrder=10;marker.add(l);
  }
  marker.visible=false;marker.renderOrder=10;scene.add(marker);
  window.addEventListener('resize',resize);
  if(window.ResizeObserver)new ResizeObserver(resize).observe($('three-stage'));
  resize();
  function loop(){requestAnimationFrame(loop);orbit.update();renderer.render(scene,camera);}
  loop();
}
function resize(){if(!renderer||!camera)return;
  const el=$('three-stage'),w=el.clientWidth,h=el.clientHeight;
  if(w<2||h<2)return;
  renderer.setSize(w,h,false);camera.aspect=w/h;camera.updateProjectionMatrix();
}
function clearLocalBranchPaths(){if(!localBranchPaths)return;scene?.remove(localBranchPaths);for(const l of localBranchPaths.children){l.geometry.dispose();l.material.dispose();}localBranchPaths=null;}
function clearPhysiologySurface(){if(!physiologySurface)return;scene?.remove(physiologySurface);physiologySurface.geometry.dispose();physiologySurface.material.dispose();physiologySurface=null;}
function clear3d(){draftTools?.clear3D();clearPhysiologySurface();clearLocalBranchPaths();if(!modelGroup)return;
  disposeSourceSection();
  for(const child of [...modelGroup.children])modelGroup.remove(child);
  state.model=null;state.meshNames=[];originalMaterials=[];
}
function viewReset(){if(!state.model||!orbit)return;
  const box=new THREE.Box3().setFromObject(state.model);
  const center=box.getCenter(new THREE.Vector3());const size=box.getSize(new THREE.Vector3());
  const radius=size.length()/2;
  if(!Number.isFinite(radius)||radius<=0)return;
  const vertical=THREE.MathUtils.degToRad(camera.fov)/2,horizontal=Math.atan(Math.tan(vertical)*camera.aspect);
  // Fit the actual projected bounding-box corners, not the bounding sphere.
  const direction=new THREE.Vector3(.16,.06,1).normalize();
  const right=new THREE.Vector3().crossVectors(new THREE.Vector3(0,1,0),direction).normalize();
  const up=new THREE.Vector3().crossVectors(direction,right).normalize();
  let distance=radius*.1;
  for(const x of [box.min.x,box.max.x])for(const y of [box.min.y,box.max.y])for(const z of [box.min.z,box.max.z]){
    const v=new THREE.Vector3(x,y,z).sub(center);
    distance=Math.max(distance,v.dot(direction)+1.12*Math.max(Math.abs(v.dot(right))/Math.tan(horizontal),Math.abs(v.dot(up))/Math.tan(vertical)));
  }
  camera.position.copy(center).add(direction.multiplyScalar(distance));
  orbit.minDistance=Math.max(radius*.05,1e-6);orbit.maxDistance=distance*12;
  camera.near=Math.max(radius*.001,1e-7);camera.far=distance*20;
  orbit.target.copy(center);orbit.update();camera.updateProjectionMatrix();
}
function updateStructureVisibility(){if(!state.model)return;
  const choice=$('structure-select').value;
  state.model.traverse(obj=>{
    if(!obj.isMesh)return;
    if(choice==='both'){obj.visible=true;return;}
    if(choice.startsWith('mesh:')){
      obj.visible=Number(choice.slice(5))===obj.userData.pulmoSurfaceIndex;return;
    }
    const name=obj.name.toLowerCase();
    obj.visible=choice==='right'?name.includes('right'):name.includes('left');
  });
}
function applySurfaceOpacity(){
  const slider=$('surface-opacity');
  if(!slider)return;
  const value=Number(slider.value)/100;
  state.surfaceOpacity=value;
  $('opacity-readout').textContent=Math.round(100*value)+'%';
  for(const m of originalMaterials){
    if(!m)return;
    if(!Number.isFinite(m.userData.pulmoBaseOpacity)){
      m.userData.pulmoBaseOpacity=m.opacity??1;
      m.userData.pulmoBaseTransparent=m.transparent;
      m.userData.pulmoBaseDepthWrite=m.depthWrite;
    }
    m.opacity=m.userData.pulmoBaseOpacity*value;
    m.transparent=value<.999||m.userData.pulmoBaseTransparent;
    m.depthWrite=value>=.999?m.userData.pulmoBaseDepthWrite:false;
    m.needsUpdate=true;
  }
}
async function sha256(buffer){
  if(!globalThis.crypto?.subtle)throw new Error('SHA-256 unavailable: use HTTPS or a localhost server for verified alignment');
  const hash=await crypto.subtle.digest('SHA-256',buffer);
  return [...new Uint8Array(hash)].map(x=>x.toString(16).padStart(2,'0')).join('');
}
async function loadModel(file){
  if(!has3d)throw new Error('Three.js GLTF library unavailable; verify internet access.');
  if(!/\.glb$/i.test(file.name))throw new Error('Choose a binary .glb model');
  if(file.size>160*1024*1024)throw new Error('GLB too large for browser inspection');
  const bytes=await file.arrayBuffer();
  const nextMeshSha=await sha256(bytes);
  const gltf=await new Promise((resolve,reject)=>new THREE.GLTFLoader().parse(bytes,'',resolve,reject));
  if(!gltf.scene)throw Error('GLB scene unavailable');
  let meshCount=0;gltf.scene.traverse(o=>{if(o.isMesh)meshCount++});if(!meshCount)throw Error('GLB has no surface meshes');
  resetReview();clear3d();state.meshSha=nextMeshSha;
  state.gltf=gltf;state.model=gltf.scene;modelGroup.add(gltf.scene);
  const meshes=[];
  gltf.scene.traverse(obj=>{
    if(!obj.isMesh)return;
    meshes.push(obj);
    obj.frustumCulled=true;
    // A generated GLB can lack normals. Derive display normals from the
    // unchanged triangles; never smooth or alter source vertex positions.
    if(!obj.geometry.getAttribute('normal'))obj.geometry.computeVertexNormals();
    // Preserve authored GLB materials, vertex colour data, geometry and units.
    const materials=Array.isArray(obj.material)?obj.material:[obj.material];
    for(const m of materials){if(!m)continue;originalMaterials.push(m);m.clippingPlanes=[];m.clipShadows=false;}
  });
  if(!meshes.length)throw new Error('GLB has no surface meshes');
  state.meshNames=meshes.map(m=>m.name);
  const select=$('structure-select');
  while(select.options.length>3)select.remove(select.options.length-1);
  meshes.forEach((mesh,i)=>{
    mesh.userData.pulmoSurfaceIndex=i;
    select.add(new Option('Isolate · '+(mesh.name||('Structure '+(i+1))), 'mesh:'+i));
  });
  select.value='both';
  $('surface-opacity').disabled=false;
  $('surface-opacity').value='100';applySurfaceOpacity();
  $('mesh-count').textContent=meshes.length+' source mesh'+(meshes.length===1?'':'es');
  $('mesh-faces').textContent=meshes.reduce((v,m)=>v+(m.geometry.index?m.geometry.index.count/3:m.geometry.attributes.position.count/3),0).toLocaleString()+' triangles';
  $('three-placeholder').hidden=true;
  $('structure-select').disabled=false;
  viewReset();applyQa();updateStructureVisibility();
  setMessage(a2LateralityConflict()?
    'A2 QUALITY REVIEW: prior RAS sign audit was wrong. Original right surface crosses physical midline. No patient-specific use.':
    a2CandidateReviewPending()?
    'Old A2 candidate relabel used reversed RAS X sign and is INVALID. Do not use for CT-linked bronchoscopy.':
    'Local GLB loaded. Geometry inspection is not clinical segmentation validation.',
    a2LateralityConflict()?'error':a2CandidateReviewPending()?'note':'ok');
}
async function loadNifti(file){
  disposeSourceSection();
  if(!/\.nii$/i.test(file.name))throw new Error('Choose an uncompressed NIfTI .nii file');
  if(file.size>800*1024*1024)throw new Error('CT file exceeds local browser size limit');
  setMessage('Reading local 3D NIfTI volume…');
  const bytes=await file.arrayBuffer();
  const nextVolume=window.PulmoNiftiSource.readNifti(bytes),nextCtSha=await sha256(bytes);
  resetReview();resetSegmentation();resetMotion();state.ctSha=nextCtSha;state.volume=nextVolume;
  state.cross=state.volume.dims.map(n=>Math.floor(n/2));
  draftTools.sync();
  $('ct-state').textContent='Loaded locally · '+(file.size/1024/1024).toFixed(1)+' MiB';
  $('source-shape').textContent=state.volume.dims.join(' × ');
  $('source-spacing').textContent=state.volume.spacing.map(x=>x.toFixed(3)).join(' / ')+' mm';
  $('slice-axial').max=state.volume.dims[2]-1;
  $('slice-axial').value=state.cross[2];
  renderSlices();validate();
  setMessage('NIfTI read locally. Compare all segmentation boundaries against the original image.','ok');
}
async function loadManifest(file){
  disposeSourceSection();
  if(!/\.json$/i.test(file.name))throw new Error('Choose a reconstruction manifest .json file');
  if(file.size>2*1024*1024)throw Error('Reconstruction manifest exceeds 2 MiB');
  const bytes=await file.arrayBuffer(),data=JSON.parse(new TextDecoder().decode(bytes)),qaSha=await sha256(bytes);
  if(!Array.isArray(data.source_shape_vox)||!Array.isArray(data.sform_RAS_mm)||
     String(data.validation||'').toUpperCase().includes('CLINICAL')){
    throw new Error('This is not a supported research CT geometry manifest.');
  }
  resetReview();state.qa=data;state.qaSha=qaSha;applyQa();renderSlices();
  setMessage(a2LateralityConflict()?a2Warning:
    a2CandidateReviewPending()?a2CandidateWarning:
    'Local manifest loaded. Registration and tissue segmentation are separate validations.',
    a2LateralityConflict()?'error':'note');
}

/* A2.3 source-verified manual points. This never labels mesh triangles,
 * changes CT voxels or grants patient-specific procedure authorization. */
function reviewIdentity(){
  if(!window.PulmoCTReview?.identity||a2CandidateReviewPending()||
     !state.volume||!state.model||!state.qa)return null;
  return window.PulmoCTReview.identity({
    ctSha:state.ctSha,meshSha:state.meshSha,qa:state.qa,
    headerValid:window.PulmoNiftiSource.matchQA(state.volume,state.qa).valid
  });
}
function resetReview(){
  state.reviewMarks=[];
  state.metric={a:null,b:null};
  renderReviewStatus();
}
function renderMetricStatus(){
  const study=reviewIdentity(),p=state.metric;
  for(const id of ['metric-a','metric-b'])$(id).disabled=!study;
  $('metric-clear').disabled=!p.a&&!p.b;
  if(!study){$('metric-result').textContent='Exact matching CT, GLB and manifest required';return;}
  if(p.a&&p.b){
    try{
      const out=window.PulmoCTReview.measureRAS(study,p.a,p.b);
      $('metric-result').textContent=out.distance_mm.toFixed(2)+' mm · A '+p.a.join('/')+' → B '+p.b.join('/');
    }catch(err){$('metric-result').textContent='Invalid source measurement';}
  }else $('metric-result').textContent=p.a
    ?'A '+p.a.join('/')+' · choose B'
    :'Mark two CT voxels for physical distance';
}
function renderReviewStatus(){
  renderMetricStatus();
  const matched=Boolean(reviewIdentity()),count=state.reviewMarks.length;
  $('review-add').disabled=!matched||count>=window.PulmoCTReview.MAX_MARKS;
  $('review-import').disabled=!matched;
  $('review-export').disabled=!matched||!count;
  $('review-clear').disabled=!count;
  $('review-status').textContent=matched
    ?count+' / '+window.PulmoCTReview.MAX_MARKS+' local observations · exact source pair verified'
    :'Exact matching CT, GLB and manifest required · no clinical approval';
  const list=$('review-list');list.replaceChildren();
  if(!count){
    const p=document.createElement('div');p.className='muted';
    p.textContent='No review marks. Select a source-verified CT position, then choose Mark CT point.';
    list.append(p);return;
  }
  for(const mark of state.reviewMarks){
    const row=document.createElement('div');row.className='review-row';
    const description=document.createElement('div');description.className='review-description';
    const strong=document.createElement('strong');strong.textContent=mark.region+' · '+mark.finding.replaceAll('-',' ');
    const txt=document.createElement('span');
    txt.textContent='i/j/k '+mark.voxel.join('/')+' · RAS '+mark.ras_mm.join('/')+' mm'+
      (mark.note?' · '+mark.note:'');
    description.append(strong,txt);
    const focus=document.createElement('button');focus.type='button';focus.textContent='Locate';
    focus.disabled=!matched;
    focus.addEventListener('click',()=>{
      if(!reviewIdentity())return;
      state.cross=mark.voxel.slice();renderSlices();
    });
    const remove=document.createElement('button');remove.type='button';remove.textContent='Remove';
    remove.setAttribute('aria-label','Remove '+mark.region+' observation at voxel '+mark.voxel.join(', '));
    remove.addEventListener('click',()=>{
      state.reviewMarks=state.reviewMarks.filter(m=>m.id!==mark.id);
      renderReviewStatus();renderSlices();
    });
    row.append(description,focus,remove);list.append(row);
  }
}
function drawReviewPoints(plane,ctx,w,h){
  if(!reviewIdentity())return;
  const marks=state.reviewMarks,dimensions=state.volume.dims,coord=state.cross;
  const axis={axial:2,coronal:1,sagittal:0}[plane];
  for(const mark of marks){
    if(mark.voxel[axis]!==coord[axis])continue;
    const v=mark.voxel;
    const x=plane==='sagittal'?v[1]:v[0];
    const y=plane==='axial'?v[1]:
      (1-v[2]/(dimensions[2]-1))*(h-1);
    const px=x+.5,py=y+.5;
    ctx.save();ctx.beginPath();ctx.arc(px,py,Math.max(3,w/125),0,Math.PI*2);
    ctx.fillStyle='rgba(228,192,141,.18)';ctx.fill();
    ctx.lineWidth=Math.max(1.4,w/420);ctx.strokeStyle='#e4c08d';ctx.stroke();
    ctx.font='bold '+Math.max(10,Math.round(w/48))+'px system-ui';
    ctx.fillStyle='#f5dfbe';ctx.fillText(mark.region,px+7,Math.max(11,py-7));
    ctx.restore();
  }
  for(const [key,point] of Object.entries(state.metric)){
    if(!point||point[axis]!==coord[axis])continue;
    const x=plane==='sagittal'?point[1]:point[0];
    const y=plane==='axial'?point[1]:(1-point[2]/(dimensions[2]-1))*(h-1);
    ctx.save();ctx.beginPath();ctx.arc(x+.5,y+.5,Math.max(4,w/110),0,2*Math.PI);
    ctx.lineWidth=1.8;ctx.strokeStyle=key==='a'?'#75bdca':'#e7bd87';ctx.stroke();
    ctx.font='bold '+Math.max(11,Math.round(w/45))+'px system-ui';
    ctx.fillStyle=key==='a'?'#8ed9e7':'#f3d1a5';
    ctx.fillText(key.toUpperCase(),x+9,y-9);ctx.restore();
  }
}

function imageBuffer(plane){
  const volume=state.volume;
  let [w,h]=[512,512];let position=()=>[0,0,0];let cross=[0,0];
  const [i,j,k]=state.cross,sp=volume.spacing;
  if(plane==='axial'){
    w=volume.dims[0];h=volume.dims[1];position=(x,y)=>[x,y,k];cross=[i,j];
  }else if(plane==='coronal'){
    w=volume.dims[0];h=Math.max(2,Math.round(volume.dims[2]*sp[2]/sp[0]));
    position=(x,y)=>[x,j,Math.min(volume.dims[2]-1,Math.round((1-y/(h-1))*(volume.dims[2]-1)))];
    cross=[i,(1-k/(volume.dims[2]-1))*(h-1)];
  }else{
    w=volume.dims[1];h=Math.max(2,Math.round(volume.dims[2]*sp[2]/sp[1]));
    position=(x,y)=>[i,x,Math.min(volume.dims[2]-1,Math.round((1-y/(h-1))*(volume.dims[2]-1)))];
    cross=[j,(1-k/(volume.dims[2]-1))*(h-1)];
  }
  return {w,h,position,cross};
}
function renderSlice(plane){
  if(!state.volume)return;
  const cv=$('mpr-'+plane);const ctx=cv.getContext('2d',{alpha:false});
  const {w,h,position,cross}=imageBuffer(plane);
  cv.width=w;cv.height=h;
  const img=ctx.createImageData(w,h);const px=img.data;
  const [level,width]=huWindows[state.window];const min=level-width/2,max=level+width/2;
  for(let y=0;y<h;y++)for(let x=0;x<w;x++){
    const p=position(x,y),value=state.volume.voxel(...p);
    const v=Math.max(0,Math.min(255,Math.round(255*(value-min)/(max-min))));
    const z=4*(x+y*w);px[z]=v;px[z+1]=v;px[z+2]=v;px[z+3]=255;
    if(seg&&$('seg-overlay').checked&&seg.at(p)){
      const label=seg.structure==='lung'?caseRecord?.labels?.[p[0]+state.volume.dims[0]*(p[1]+state.volume.dims[1]*p[2])]:null;
      const color=label===1?[118,166,220]:label===2?[220,143,137]:[255,178,70];
      for(let h=0;h<3;h++)px[z+h]=Math.round(v*.58+color[h]*.42);
    }
    if(caseRecord?.airway&&$('ui-layer-airway').checked&&caseRecord.airway.mask[p[0]+state.volume.dims[0]*(p[1]+state.volume.dims[1]*p[2])]){const color=[232,213,157];for(let h=0;h<3;h++)px[z+h]=Math.round(px[z+h]*.3+color[h]*.7);}
    const quant=caseRecord?.quantitative,mode=$('ui-layer-quantitative').value;
    if(quant&&mode!=='off'){
      const q=p.map((v,i)=>Math.floor(v/quant.meta.stride_vox[i])),[nx,ny]=quant.meta.grid_shape,i=5*(q[0]+nx*(q[1]+ny*q[2]));
      const native=p[0]+state.volume.dims[0]*(p[1]+state.volume.dims[1]*p[2]);
      if(caseRecord.labels[native]&&!caseRecord.airway.mask[native]&&quant.fields[i]>0&&(mode!=='tissue'||quant.fields[i+4]>0)){
       const value=mode==='mean'?(quant.fields[i+1]+1000)/550:mode==='sd'?quant.fields[i+2]/200:quant.fields[i+3];
       const t=Math.max(0,Math.min(1,value)),c=[Math.round(55+185*t),Math.round(145-50*t),Math.round(215-160*t)];for(let h=0;h<3;h++)px[z+h]=Math.round(px[z+h]*.35+c[h]*.65);
      }
    }
    const vascular=caseRecord?.vascular;
    if(vascular&&$('ui-layer-vascular').checked){const q=p.map((v,i)=>Math.floor(v/vascular.meta.stride_vox[i])),[nx,ny]=vascular.meta.grid_shape;if(vascular.labels[q[0]+nx*(q[1]+ny*q[2])]){const c=[199,142,227];for(let h=0;h<3;h++)px[z+h]=Math.round(px[z+h]*.35+c[h]*.65);}}
    const fissure=caseRecord?.fissure;
    if(fissure&&$('ui-layer-fissure').checked){
      const q=p.map((v,i)=>Math.floor(v/fissure.meta.stride_vox[i]));
      const [nx,ny]=fissure.meta.grid_shape,score=fissure.score[q[0]+nx*(q[1]+ny*q[2])];
      if(score>=fissure.meta.threshold){const alpha=.28+.42*score/255,colour=[84,230,219];for(let h=0;h<3;h++)px[z+h]=Math.round(px[z+h]*(1-alpha)+colour[h]*alpha);}
    }
  }
  const preview=draftTools.preview();
  if(preview?.size){
    const [nx,ny]=state.volume.dims;
    for(let y=0;y<h;y++)for(let x=0;x<w;x++){
      const [i,j,k]=position(x,y),change=preview.get(i+nx*(j+ny*k));
      if(change){const z=4*(x+y*w);px[z]=change[2]?36:250;px[z+1]=change[2]?225:80;px[z+2]=change[2]?190:108;}
    }
  }
  ctx.putImageData(img,0,0);
  draftTools.drawGraphSlice(plane,ctx,h);
  const contour=draftTools.contour(plane);
  if(contour){ctx.strokeStyle='#24e1be';ctx.fillStyle='#24e1be';ctx.lineWidth=1.5;ctx.beginPath();
   for(let n=0;n<contour.length;n++){const [a,b]=contour[n],y=plane==='axial'?b:(1-b/Math.max(1,state.volume.dims[2]-1))*(h-1);if(n)ctx.lineTo(a+.5,y+.5);else ctx.moveTo(a+.5,y+.5);}
   ctx.stroke();for(const [a,b] of contour){const y=plane==='axial'?b:(1-b/Math.max(1,state.volume.dims[2]-1))*(h-1);ctx.fillRect(a-1,y-1,3,3);}
  }
  ctx.lineWidth=Math.max(.7,w/512);ctx.strokeStyle='rgba(222,183,131,.85)';
  ctx.beginPath();ctx.moveTo(cross[0]+.5,0);ctx.lineTo(cross[0]+.5,h);
  ctx.moveTo(0,cross[1]+.5);ctx.lineTo(w,cross[1]+.5);ctx.stroke();
  const roi=draftTools.roiOutline(plane);
  if(roi){ctx.save();ctx.strokeStyle='#e3bd78';ctx.lineWidth=1;ctx.setLineDash([4,3]);ctx.strokeRect(roi[0],roi[1],roi[2],roi[3]);ctx.restore();}
  drawReviewPoints(plane,ctx,w,h);
  const [i,j,k]=state.cross;
  $('plane-'+plane).textContent=plane==='axial'?`k ${k} / ${state.volume.dims[2]-1}`:
    plane==='coronal'?`j ${j} / ${state.volume.dims[1]-1}`:`i ${i} / ${state.volume.dims[0]-1}`;
}
function renderSlices(){
  if(!state.volume)return;
  for(const plane of ['axial','coronal','sagittal'])renderSlice(plane);
  $('slice-axial').value=state.cross[2];
  $('slice-readout').textContent='i '+state.cross[0]+' · j '+state.cross[1]+' · k '+state.cross[2];
  const [i,j,k]=state.cross;
  $('ras-readout').textContent='RAS '+state.volume.ras(i,j,k).map(x=>x.toFixed(1)).join(' / ')+' mm';
  updateMarker();draftTools.update3D();applyClipping();renderMetricStatus();renderMotion();refreshRouteContext();scheduleScientific();
}
function updateMarker(){
  if(!marker)return;
  const match=state.volume&&state.qa&&state.meshSha===state.qa.mesh_sha256&&state.ctSha===state.qa.source_sha256&&window.PulmoNiftiSource.matchQA(state.volume,state.qa).valid;
  marker.visible=Boolean(match&&state.qa.model_from_ras_mm&&state.model&&$('cross-3d').checked);
  if(!marker.visible)return;
  try{
    const ras=state.volume.ras(...state.cross);
    const xyz=window.PulmoNiftiSource.getWorldFromRAS(ras,state.qa);
    marker.position.set(...xyz);
  }catch(err){marker.visible=false;setMessage(err.message,'warn')}
}
function applyClipping(){
  // The inspector source section is a local CT pixel plane in the registered
  // model frame, not a mesh-material WebGL clip. The old clipping path could
  // blank both lung meshes in Chromium, although the plane crossed both.
  const match=state.volume&&state.qa&&state.model&&
    state.meshSha===state.qa.mesh_sha256&&state.ctSha===state.qa.source_sha256&&
    window.PulmoNiftiSource.matchQA(state.volume,state.qa).valid;
  const wants=Boolean($('clip-toggle').checked&&match&&state.qa.model_from_ras_mm);
  if(!wants){
    if(sourceSection)sourceSection.setVisible(false);
    return;
  }
  if(!window.PulmoXRCTSpatial?.create||!modelGroup){
    $('clip-toggle').checked=false;
    setMessage('CT source plane unavailable; original surfaces preserved.','error');
    return;
  }
  try{
    const study={volume:state.volume,manifest:state.qa,ctSha:state.ctSha,
      meshSha:state.meshSha,meshVerified:true};
    const gate=window.PulmoXRCTSpatial.gate(study);
    if(!gate.ok)throw Error(gate.reason);
    const key=state.ctSha+':'+state.meshSha;
    if(sourceSection&&sourceSectionKey!==key)disposeSourceSection();
    if(!sourceSection){
      sourceSection=window.PulmoXRCTSpatial.create(THREE,modelGroup,study);
      sourceSectionKey=key;
    }
    const direction=$('section-plane').value;
    const axis={sagittal:0,coronal:1,axial:2}[direction];
    if(!Number.isInteger(axis))throw Error('Invalid CT section orientation');
    sourceSection.setIndex(direction,state.cross[axis]);
    for(const mesh of sourceSection.group.children){
      mesh.visible=mesh.userData.plane===direction;
      // Translucent actual CT intensities, legible in front of the surface.
      // Original lung materials, geometry, and camera are never modified.
      mesh.material.depthTest=false;
      mesh.material.opacity=.70;
    }
    sourceSection.setVisible(true);
  }catch(error){
    if(sourceSection)sourceSection.setVisible(false);
    $('clip-toggle').checked=false;
    setMessage('3D CT section unavailable: '+String(error.message||error),'error');
  }
}
function clickSlice(plane,ev){
  if(!state.volume)return;
  const cv=$('mpr-'+plane),rect=cv.getBoundingClientRect();
  // Canvas uses object-fit:contain; ignore letterbox margins when clicked.
  const factor=Math.min(rect.width/cv.width,rect.height/cv.height);
  const width=cv.width*factor,height=cv.height*factor;
  const left=rect.left+(rect.width-width)/2,top=rect.top+(rect.height-height)/2;
  if(ev.clientX<left||ev.clientX>left+width||ev.clientY<top||ev.clientY>top+height)return;
  const x=Math.max(0,Math.min(1,(ev.clientX-left)/width));
  const y=Math.max(0,Math.min(1,(ev.clientY-top)/height));
  if(plane==='axial'){
    state.cross[0]=Math.round(x*(state.volume.dims[0]-1));
    state.cross[1]=Math.round(y*(state.volume.dims[1]-1));
  }else if(plane==='coronal'){
    state.cross[0]=Math.round(x*(state.volume.dims[0]-1));
    state.cross[2]=Math.round((1-y)*(state.volume.dims[2]-1));
  }else{
    state.cross[1]=Math.round(x*(state.volume.dims[1]-1));
    state.cross[2]=Math.round((1-y)*(state.volume.dims[2]-1));
  }
  renderSlices();
}
async function processFile(file){
  if(caseWorker||caseAttaching){setMessage('Finish or cancel the active computational case first.','note');return;}
  try{
    if(!file)return;
    clearPhysiologySurface();clearLocalBranchPaths();caseRecord=null;$('case-export-integrated').disabled=true;$('ui-layer-fissure').checked=false;$('ui-layer-fissure').disabled=true;$('ui-layer-airway').checked=false;$('ui-layer-airway').disabled=true;$('ui-layer-vascular').checked=false;$('ui-layer-vascular').disabled=true;$('ui-layer-quantitative').value='off';$('ui-layer-quantitative').disabled=true;$('case-asset-summary').textContent='';$('case-processing-status').textContent='Manual source inspection';
    if(/\.nii$/i.test(file.name))await loadNifti(file);
    else if(/\.glb$/i.test(file.name))await loadModel(file);
    else if(/\.json$/i.test(file.name))await loadManifest(file);
    else throw new Error('Only .nii, .glb and .json sources are supported');
    const label=/\.nii$/i.test(file.name)?'ct-file':/\.glb$/i.test(file.name)?'mesh-file':'manifest-file';
    $(label+'-name').textContent=file.name;
  }catch(err){setMessage(String(err.message||err),'error');console.error('PulmoSIMU source import',err);}
}
let caseWorker=null,caseAttaching=false,caseRecord=null;
function caseBusy(busy,cancellable=true){
 for(const id of ['case-ct-file','ct-file','mesh-file','manifest-file','seg-mask','seg-manifest'])$(id).disabled=busy;
 $('case-processing-progress').hidden=!busy;
 $('case-cancel').hidden=!busy||!cancellable;
}
function caseStatus(message){$('case-processing-status').textContent=message;}
$('case-cancel').addEventListener('click',()=>{
 if(!caseWorker)return;
 caseWorker.terminate();caseWorker=null;caseBusy(false);caseStatus('Cancelled; previous study retained');
});
$('case-ct-file').addEventListener('change',e=>{
 const file=e.target.files?.[0];e.target.value='';
 if(!file||caseWorker||caseAttaching)return;
 if(!/\.nii$/i.test(file.name)){caseStatus('Choose uncompressed chest CT .nii');return;}
 let worker;
 try{worker=new Worker('./anatomy/local-ct-case-worker.js?v=PHY-C08');}catch(err){caseStatus('Worker unavailable: '+err.message);return;}
 caseWorker=worker;caseBusy(true);caseStatus('Starting local computational case');
 worker.onerror=err=>{if(caseWorker!==worker)return;worker.terminate();caseWorker=null;caseBusy(false);caseStatus('Worker failed: '+(err.message||'unknown error'));};
 worker.onmessage=async ev=>{
  if(caseWorker!==worker)return;
  const data=ev.data;
  if(data.type==='progress'){caseStatus(data.message);return;}
  worker.terminate();caseWorker=null;
  if(data.type==='error'){caseBusy(false);caseStatus('Processing rejected: '+data.message);return;}
  if(data.type!=='complete'){caseBusy(false);caseStatus('Unexpected worker result');return;}
  caseAttaching=true;caseBusy(true,false);caseStatus('Opening generated case');
  try{
   const report=data.report,assets=report.assets;
   const generated=new Map([['airspace-candidate.glb',data.glb],['mask.raw',data.mask],['reconstruction.json',data.manifest],['mask.json',data.segmentation],['airspace-labels.raw',data.labels],['airspace-labels.json',data.labelMeta],['fissure-score.raw',data.fissureScore],['fissure-regions.raw',data.fissureRegions],['fissure-evidence.json',data.fissureMeta],['airway-candidate.raw',data.airwayMask],['airway-candidate.json',data.airwayMeta],['vascular-score.raw',data.vascularScore],['vascular-labels.raw',data.vascularLabels],['vascular-scale.raw',data.vascularScale],['vascular-evidence.json',data.vascularMeta],['quantitative-fields.f32',data.quantFields],['quantitative-ct.json',data.quantMeta],['integrated-case.json',data.registryBytes]]);
   for(const [name,bytes] of generated){
    if(bytes.byteLength!==assets[name].bytes||await sha256(bytes)!==assets[name].sha256)throw Error('Generated asset integrity mismatch: '+name);
   }
   // Clear the prior case before committing a different source. Never bind a
   // previous model or mask to the newly selected CT.
   const labelBytes=new Uint8Array(data.labels),maskBytes=new Uint8Array(data.mask),labelMeta=JSON.parse(new TextDecoder().decode(data.labelMeta));
   if(labelBytes.length!==maskBytes.length||labelMeta.ct_sha256!==report.source_sha256||labelMeta.mask_sha256!==assets['mask.raw'].sha256||labelMeta.labelmap_sha256!==assets['airspace-labels.raw'].sha256)throw Error('Label-map identity mismatch');
   for(let i=0;i<labelBytes.length;i++)if(Boolean(labelBytes[i])!==Boolean(maskBytes[i])||labelBytes[i]&&!Object.hasOwn(labelMeta.labels,labelBytes[i]))throw Error('Label-map support mismatch');
   const fm=JSON.parse(new TextDecoder().decode(data.fissureMeta)),fs=new Uint8Array(data.fissureScore),fr=new Uint8Array(data.fissureRegions);
   if(fm.schema!=='pulmo.fissure-evidence/1'||fm.ct_sha256!==report.source_sha256||fm.labelmap_sha256!==assets['airspace-labels.raw'].sha256||fm.score_sha256!==assets['fissure-score.raw'].sha256||fm.regions_sha256!==assets['fissure-regions.raw'].sha256||!Array.isArray(fm.grid_shape)||fm.grid_shape.length!==3||!Array.isArray(fm.stride_vox)||fm.stride_vox.length!==3||fm.grid_shape.some((n,i)=>!Number.isInteger(n)||n<1||!Number.isInteger(fm.stride_vox[i])||fm.stride_vox[i]<1||n!==Math.ceil(labelMeta.dimensions[i]/fm.stride_vox[i]))||fs.length!==fm.grid_shape.reduce((a,b)=>a*b,1)||fr.length!==fs.length)throw Error('Fissure evidence identity mismatch');
   const am=JSON.parse(new TextDecoder().decode(data.airwayMeta)),ab=new Uint8Array(data.airwayMask);
   if(am.schema!=='pulmo.airway-candidate/1'||am.ct_sha256!==report.source_sha256||am.mask_sha256!==assets['airway-candidate.raw'].sha256||JSON.stringify(am.dimensions)!==JSON.stringify(labelMeta.dimensions)||JSON.stringify(am.voxel_to_ras_mm)!==JSON.stringify(labelMeta.voxel_to_ras_mm)||ab.length!==maskBytes.length||!['CANDIDATE','MASK_ONLY','UNRESOLVED','NOT_ASSESSED'].includes(am.status))throw Error('Airway source identity mismatch');
   let airwayCount=0;for(const v of ab){if(v>1)throw Error('Invalid airway binary mask');airwayCount+=v;}
   if(airwayCount!==am.retained_voxels)throw Error('Airway voxel count mismatch');
   const vm=JSON.parse(new TextDecoder().decode(data.vascularMeta)),vs=new Uint8Array(data.vascularScore),vl=new Uint8Array(data.vascularLabels),vk=new Uint8Array(data.vascularScale);
   if(vm.schema!=='pulmo.vascular-candidate/1'||vm.ct_sha256!==report.source_sha256||vm.labelmap_sha256!==assets['airspace-labels.raw'].sha256||vm.airway_mask_sha256!==assets['airway-candidate.raw'].sha256||vm.score_sha256!==assets['vascular-score.raw'].sha256||vm.labels_sha256!==assets['vascular-labels.raw'].sha256||vm.scale_sha256!==assets['vascular-scale.raw'].sha256||JSON.stringify(vm.grid_shape)!==JSON.stringify(fm.grid_shape)||JSON.stringify(vm.stride_vox)!==JSON.stringify(fm.stride_vox)||vs.length!==fs.length||vl.length!==fs.length||vk.length!==fs.length)throw Error('Vascular source identity mismatch');
   let vesselCount=0;for(let i=0;i<vl.length;i++){if(vl[i]>2||vk[i]>vm.scales_mm.length||(vl[i]&&vs[i]<vm.threshold))throw Error('Invalid vascular field');vesselCount+=vl[i]>0;}
   if(vesselCount!==vm.retained_cells)throw Error('Vascular cell count mismatch');
   const qm=JSON.parse(new TextDecoder().decode(data.quantMeta)),qf=new Float32Array(data.quantFields);
   if(qm.schema!=='pulmo.local-quantitative-ct/1'||qm.ct_sha256!==report.source_sha256||qm.labelmap_sha256!==assets['airspace-labels.raw'].sha256||qm.airway_mask_sha256!==assets['airway-candidate.raw'].sha256||qm.fields_sha256!==assets['quantitative-fields.f32'].sha256||JSON.stringify(qm.grid_shape)!==JSON.stringify(fm.grid_shape)||JSON.stringify(qm.stride_vox)!==JSON.stringify(fm.stride_vox)||qf.length!==fs.length*5)throw Error('Quantitative source identity mismatch');
   let qCount=0,qValid=0;
   for(let i=0;i<qf.length;i+=5){const [n,mean,sd,t,valid]=qf.subarray(i,i+5);if(![n,mean,sd,t,valid].every(Number.isFinite)||!Number.isInteger(n)||!Number.isInteger(valid)||n<0||valid<0||valid>n||sd<0||t<0||t>1)throw Error('Invalid quantitative field');qCount+=n;qValid+=valid;}
   if(qCount!==qm.global.voxels||qValid!==qm.global.model_valid_voxels||qCount+qm.excluded_airway_voxels!==report.quality.source_voxels)throw Error('Quantitative support mismatch');
   caseRecord=null;state.qa=null;state.qaSha=null;state.meshSha=null;clear3d();
   $('three-placeholder').hidden=false;$('mesh-file-name').textContent='No file';$('manifest-file-name').textContent='No file';
   $('case-asset-summary').textContent='';
   await loadNifti(file);
   if(state.ctSha!==report.source_sha256)throw Error('Selected source changed');
   const registry=window.PulmoIntegratedCase.validate(JSON.parse(new TextDecoder().decode(data.registryBytes)),report,state.volume,JSON.parse(new TextDecoder().decode(data.manifest)).model_from_ras_mm);
   await loadModel(new File([data.glb],'airspace-candidate.glb'));
   await loadManifest(new File([data.manifest],'reconstruction.json'));
   segManifest=JSON.parse(new TextDecoder().decode(data.segmentation));
   segBytes=new Uint8Array(data.mask);segDigest=assets['mask.raw'].sha256;
   seg=segLabels.register(window.PulmoSegmentation.bind(currentStudy(),segManifest,segBytes,segDigest));
   segManifest=segBytes=pendingSegDigest=null;
   if(!currentStudy().surface)throw Error('Generated surface did not bind');
   updateSegUI('Generated airspace candidate · unreviewed');renderSlices();
   $('ct-file-name').textContent=file.name;
   $('mesh-file-name').textContent='airspace-candidate.glb · generated';
   $('manifest-file-name').textContent='reconstruction.json · generated';
   caseRecord={report,source:file,glb:data.glb,manifest:data.manifest,segmentation:data.segmentation,mask:data.mask,labels:labelBytes,labelMeta:data.labelMeta,fissure:{meta:fm,score:fs,regions:fr},airway:{meta:am,mask:ab},vascular:{meta:vm,score:vs,labels:vl,scale:vk},quantitative:{meta:qm,fields:qf},registry,generated};
   $('case-export-integrated').disabled=false;
   $('ui-layer-quantitative').disabled=!qCount;$('ui-layer-quantitative').value='off';
   $('ui-layer-vascular').disabled=!vesselCount;$('ui-layer-vascular').checked=false;
   $('ui-layer-airway').disabled=!airwayCount;$('ui-layer-airway').checked=false;
   $('ui-layer-fissure').disabled=fm.status!=='EVIDENCE_COMPUTED';$('ui-layer-fissure').checked=false;
   renderSlices();
   caseStatus('Case ready · '+(report.quality.bilateral_partition.status==='BILATERAL_CANDIDATES'?'bilateral airspace candidates':'laterality unresolved'));
   $('case-asset-summary').textContent='Case '+report.source_sha256.slice(0,12)+' · local session\n'+
      report.quality.triangles.toLocaleString()+' triangles · '+report.quality.candidate_volume_ml.toFixed(0)+' mL candidate\n'+
      'Native CT recheck · '+report.quality.removed_coarse_voxels.toLocaleString()+' voxels removed\n'+
      report.quality.component_metrics.length+' candidate components · surface grid '+report.quality.analysis_grid.join(' × ')+'\n'+
      (report.quality.bilateral_partition.status==='BILATERAL_CANDIDATES'?'Bilateral candidate partition':'Laterality unresolved · '+report.quality.bilateral_partition.reason)+'\n'+
      'Fissure evidence: '+(fm.status==='EVIDENCE_COMPUTED'?fm.strong_sheet_cells.toLocaleString()+' strong grid samples; '+fm.sides.map(x=>x.side+': '+x.status.toLowerCase().replaceAll('_',' ')).join(' · '):fm.reason)+'\n'+
      'Airway: '+am.status.toLowerCase().replaceAll('_',' ')+' · '+am.slice_components+' tracked sections · '+(am.branching_events||0)+' branch events\n'+
      'Vascular: '+vm.status.toLowerCase().replaceAll('_',' ')+' · '+vm.retained_cells.toLocaleString()+' grid cells · artery/vein unresolved\n'+
      'Quantitative CT: '+qm.global.voxels.toLocaleString()+' candidate voxels · '+(qm.global.mean_HU===null?'unassessed':qm.global.mean_HU.toFixed(1)+' HU mean')+' · phase unknown\n'+
      'Anatomical review required; navigation remains blocked.';
   setMessage('Computational case created. Source, candidate mask, surface and manifest are linked locally.','ok');
  }catch(err){caseRecord=null;$('case-export-integrated').disabled=true;$('ui-layer-fissure').checked=false;$('ui-layer-fissure').disabled=true;$('ui-layer-airway').checked=false;$('ui-layer-airway').disabled=true;$('ui-layer-vascular').checked=false;$('ui-layer-vascular').disabled=true;$('ui-layer-quantitative').value='off';$('ui-layer-quantitative').disabled=true;state.qa=null;state.qaSha=null;state.meshSha=null;clear3d();resetSegmentation();$('three-placeholder').hidden=false;$('mesh-file-name').textContent='No file';$('manifest-file-name').textContent='No file';applyQa();renderSlices();caseStatus('Case attachment failed: '+err.message);}
  finally{caseAttaching=false;caseBusy(false);}
 };
 worker.postMessage({file});
});
window.PulmoShowPhysiologySurface=(view,factor)=>{
 clearPhysiologySurface();
 if(!scene||!caseRecord||!view||view.source_sha256!==caseRecord.report.source_sha256||view.registry_sha256!==caseRecord.report.assets['integrated-case.json'].sha256||view.fields.kind!=='solid_surface'||!Number.isFinite(factor)||factor<0||factor>1)return false;
 const f=view.fields,M=caseRecord.registry.frames.model.model_from_ras_mm,positions=[],colors=[];
 const max=Math.max(0,...f.face_von_mises_Pa);
 for(let j=0;j<f.triangles.length;j++){
  const t=max?f.face_von_mises_Pa[j]/max:0,c=new THREE.Color().setRGB(.18+.72*t,.52-.32*t,.78-.62*t);
  for(const i of f.triangles[j]){
   const p=f.nodes_RAS_mm[i].map((x,k)=>x+factor*f.displacement_RAS_mm[i][k]);
   positions.push(...M.slice(0,3).map(row=>row[0]*p[0]+row[1]*p[1]+row[2]*p[2]+row[3]));colors.push(c.r,c.g,c.b);
  }
 }
 const g=new THREE.BufferGeometry();g.setAttribute('position',new THREE.Float32BufferAttribute(positions,3));g.setAttribute('color',new THREE.Float32BufferAttribute(colors,3));g.computeVertexNormals();
 physiologySurface=new THREE.Mesh(g,new THREE.MeshBasicMaterial({vertexColors:true,side:THREE.DoubleSide,depthTest:false,transparent:true,opacity:.85}));physiologySurface.renderOrder=14;scene.add(physiologySurface);return true;
};
window.PulmoShowLocalBranchPaths=(source,ids)=>{
 clearLocalBranchPaths();
 if(!scene||!caseRecord||source!==caseRecord.report.source_sha256||state.ctSha!==source||!Array.isArray(ids)||!ids.length)return 0;
 const matrix=caseRecord.registry.frames.model.model_from_ras_mm,graph=caseRecord.airway.meta.local_branches;
 localBranchPaths=new THREE.Group();
 for(const b of graph.branches)if(ids.includes(b.id)){
  const points=b.points_RAS_mm.map(p=>new THREE.Vector3(...matrix.slice(0,3).map(row=>row[0]*p[0]+row[1]*p[1]+row[2]*p[2]+row[3])));
  const line=new THREE.Line(new THREE.BufferGeometry().setFromPoints(points),new THREE.LineBasicMaterial({color:0xe1bb78,depthTest:false,transparent:true,opacity:.95}));line.renderOrder=12;localBranchPaths.add(line);
 }
 scene.add(localBranchPaths);return localBranchPaths.children.length;
};
window.PulmoLocalAirwayData=()=>caseRecord?structuredClone({source_sha256:caseRecord.report.source_sha256,airway_sha256:caseRecord.report.assets['airway-candidate.json'].sha256,graph:caseRecord.airway.meta.local_branches}):null;
window.PulmoLocalCaseStatus=()=>caseRecord?structuredClone({...caseRecord.report,registry:caseRecord.registry}):null;
$('case-export-integrated').addEventListener('click',async()=>{
 const record=caseRecord;if(!record||caseWorker||caseAttaching)return;
 const button=$('case-export-integrated');button.disabled=true;
 try{
  const entries=[['source.nii',record.source],...record.generated];
  for(const [name,bytes] of entries){
   const meta=record.report.assets[name],size=bytes instanceof Blob?bytes.size:bytes.byteLength;
   if(!meta||size!==meta.bytes||await sha256(bytes instanceof Blob?await bytes.arrayBuffer():bytes)!==meta.sha256)throw Error('Asset changed: '+name);
  }
  if(record!==caseRecord)throw Error('Active case changed');
  const archive=window.PulmoIntegratedCase.tar([...entries,['case-report.json',JSON.stringify(record.report,null,2)]]);
  const url=URL.createObjectURL(archive),a=document.createElement('a');a.href=url;a.download='PulmoSIMU_case_'+record.report.source_sha256.slice(0,12)+'.tar';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),60000);
  setMessage('Integrated research case archive prepared locally.','ok');
 }catch(e){setMessage('Case export rejected: '+e.message,'error');}
 finally{button.disabled=!caseRecord;}
});
window.PulmoCaseDisplay=Object.freeze({
 get surfaceVisible(){return Boolean(state.model?.visible);},
 componentVisible(name){let result=false;state.model?.traverse(o=>{if(o.isMesh&&o.name===name)result=o.visible;});return result;},
 setComponentVisible(name,value){if(!caseRecord||!state.model)return false;let result=false;state.model.traverse(o=>{if(o.isMesh&&o.name===name){o.visible=Boolean(value);result=o.visible;}});return result;},
 setSurfaceVisible(value){if(!caseRecord||!state.model)return false;state.model.visible=Boolean(value);return state.model.visible;}
});
for(const [id,accept] of [['ct-file','.nii'],['mesh-file','.glb'],['manifest-file','.json']]){
  $(id).accept=accept;
  $(id).addEventListener('change',async e=>{await processFile(e.target.files?.[0]);e.target.value='';});
}
$('ui-layer-fissure').addEventListener('change',renderSlices);
$('ui-layer-airway').addEventListener('change',renderSlices);
$('ui-layer-vascular').addEventListener('change',renderSlices);
$('ui-layer-quantitative').addEventListener('change',renderSlices);
// SEG.01–03: transient proposals on the bound binary mask only.
function installDraftTools(){
 const panel=document.createElement('div');
 panel.className='review-controls';
 panel.innerHTML=`
 <label>Active label <select id="draft-label"></select></label>
 <label>New label <select id="draft-new-label"><option>airway_lumen</option><option>RUL</option><option>RML</option><option>RLL</option><option>LUL</option><option>LLL</option><option>pulmonary_artery</option><option>pulmonary_vein</option><option>lung</option></select></label><button id="draft-create-label">Create empty label</button>
 <label><input id="draft-lock" type="checkbox"> Lock active label</label>
 <button id="draft-nifti">Export draft NIfTI</button><button id="draft-obj">Export voxel surface OBJ</button>
 <details id="draft-revisions" style="width:100%;border-top:1px solid #444;padding:8px 0"><summary><strong>Saved anatomical revisions</strong></summary>
 <div style="display:flex;flex-direction:column;gap:7px;padding-top:8px">
 <small>Explicit local snapshots of the active label. Reopen the exact CT and same base mask (or recreate the same empty label). No CT or mesh is saved here. Use approved research data only; browser storage is not encrypted by this app and can be cleared.</small>
 <label>Revision name <input id="rev-name" type="text" maxlength="80" placeholder="e.g. Initial threshold"></label><button id="rev-save">Save current revision</button>
 <label>Saved revision <select id="rev-list" aria-label="Saved revision"></select></label>
 <button id="rev-compare">Compare with current draft</button><button id="rev-restore">Preview restore</button>
 <button id="rev-export">Export revision JSON</button><label>Import revision JSON <input type="file" id="rev-import" accept=".json,application/json"></label>
 <button id="rev-delete">Delete selected revision</button><button id="rev-clear">Clear all local revisions</button>
 <div id="rev-status" role="status" style="white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px"></div>
 </div></details>
 <label>Tool <select id="draft-mode"><option value="move">Navigate</option><option value="paint">Paint</option><option value="erase">Erase</option><option value="range">Threshold brush</option><option value="grow">Seeded HU region (3D)</option><option value="polygon">Polygon add</option><option value="polygon-erase">Polygon erase</option><option value="polygon-interpolate">Interpolate contours</option></select></label>
 <label>Radius (mm) <input id="draft-radius" type="number" min=".25" max="25" step=".25" value="2" style="width:5em"></label>
 <label>Min HU <input id="draft-min" type="number" value="-1024" style="width:6em"></label>
 <label>Max HU <input id="draft-max" type="number" value="-500" style="width:6em"></label>
 <button id="draft-apply">Apply proposal</button><button id="draft-cancel">Cancel</button>
 <button id="draft-undo">Undo</button><button id="draft-redo">Redo</button>
 <button id="draft-exclude">Exclude at crosshair</button><button id="draft-exclude-clear">Clear exclusions</button>
 <button id="draft-close-polygon">Close polygon</button>
 <label>Reopen saved patch <input type="file" id="draft-import" accept=".json,application/json"></label>
 <label><input id="draft-3d" type="checkbox"> Show sampled edited voxels in registered 3D</label>
 <div style="width:100%;border-top:1px solid #444;padding-top:8px"><strong>Volumetric tools · crosshair ROI</strong></div>
 <label>ROI half-width (mm) <input id="draft-roi" type="number" min="1" max="50" value="10" style="width:5em"></label>
 <label>Operation <select id="draft-operation"><option value="dilate">Dilate</option><option value="erode">Erode</option><option value="open">Open · remove small protrusions</option><option value="close">Close · fill small gaps</option><option value="keep-component">Keep crosshair-connected component</option><option value="fill-cavities">Fill enclosed cavities (ROI)</option><option value="threshold-add">HU threshold · add</option><option value="threshold-replace">HU threshold · replace ROI</option><option value="otsu-low">Adaptive Otsu · lower-HU class</option><option value="otsu-high">Adaptive Otsu · higher-HU class</option></select></label>
 <label>Cavity max (mm³) <input id="draft-cavity" type="number" min="1" max="5000" value="100" style="width:5em"></label>
 <button id="draft-process">Preview operation</button><button id="draft-audit">Check label consistency</button><button id="draft-job-cancel">Cancel calculation</button>
 <div style="width:100%;border-top:1px solid #444;padding-top:8px"><strong>Surface reconstruction & QA</strong></div>
 <label>Method <select id="draft-algorithm"><option value="tetra">Interpolated · marching tetrahedra</option><option value="voxel">Voxel-cell boundary</option></select></label>
 <label>Surface sampling <select id="draft-stride"><option value="1">Native voxels</option><option value="2">2× blocks</option><option value="4" selected>4× blocks</option><option value="8">8× blocks</option></select></label>
 <label>Smoothing <select id="draft-smooth"><option value="0">Off</option><option value="2">2 iterations</option><option value="4">4 iterations</option><option value="8">8 iterations</option></select></label>
 <label>Target reduction <select id="draft-reduction"><option value="0">Off</option><option value="25">25%</option><option value="50">50%</option></select></label>
 <label>Max displacement <select id="draft-displacement"><option value="0.5">0.5 mm</option><option value="0.75" selected>0.75 mm</option><option value="1">1 mm</option><option value="2">2 mm</option></select></label>
 <button id="draft-surface">Rebuild draft preview</button><button id="draft-hide-surface">Clear preview</button>
 <label>Compare <select id="draft-compare"><option value="final">Refined output</option><option value="raw">Before refinement</option></select></label>
 <button id="draft-mesh-export">Export output OBJ</button><button id="draft-report">Export mesh QA JSON</button>
 <div id="draft-mesh-qa" style="width:100%;white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px" role="status"></div>
 <div id="draft-surface-view" style="width:100%" hidden><canvas id="draft-surface-canvas" width="360" height="250" style="width:100%;background:#151b20;border-radius:4px" aria-label="Rotatable draft surface in native CT coordinates"></canvas><label>Orbit <input id="draft-orbit" type="range" min="-180" max="180" value="0"></label></div>
 <details id="draft-graph" style="width:100%;border-top:1px solid #444;padding:8px 0"><summary><strong>Revision-linked centerline candidates</strong></summary>
 <div style="display:flex;flex-direction:column;gap:7px;padding-top:8px">
 <small>Airway lumen, pulmonary artery or pulmonary vein only. Root and optional terminal landmarks are selected in the CT. No automatic bridges, vessel classification or simulation admission.</small>
 <button id="graph-root">Set root at crosshair</button><button id="graph-terminal">Add terminal at crosshair</button><button id="graph-clear-seeds">Clear landmarks</button><div id="graph-seeds" style="font-size:12px;overflow-wrap:anywhere"></div>
 <label>Method <select id="graph-method"><option value="tree">Rooted path candidate (tree)</option><option value="topology">Conservative topology skeleton</option></select></label>
 <label>Maximum extraction paths <select id="graph-budget"><option value="16">16</option><option value="32">32</option><option value="48" selected>48</option><option value="64">64</option></select></label>
 <button id="graph-build">Generate candidate graph</button><button id="graph-clear">Clear graph</button>
 <div id="graph-report" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere"></div>
 <label>Inspect branch <select id="graph-branch"></select></label><div id="graph-branch-info" style="font-size:12px;white-space:pre-wrap"></div>
 <label>Position along branch <input id="graph-position" type="range" min="0" max="100" value="50"></label><button id="graph-jump">Center CT on branch point</button>
 <label><input id="graph-overlay" type="checkbox" checked> Candidate points on CT slices</label>
 <canvas id="graph-canvas" width="360" height="220" style="width:100%;background:#151b20;border-radius:4px" aria-label="Native RAS centerline candidate projection"></canvas><label>Orbit <input id="graph-orbit" type="range" min="-180" max="180" value="0"></label>
 <details style="border-top:1px solid #444;padding:6px 0"><summary><strong>Guided centerline correction · A5.5</strong></summary>
 <div style="display:flex;flex-direction:column;gap:6px;padding-top:6px"><small>Choose two positions along the selected branch with its slider, then click a native CT slice to choose a waypoint inside the lumen. The original graph and mask stay unchanged.</small>
 <button id="guide-start">Set start at branch position</button><button id="guide-end">Set end at branch position</button><button id="guide-waypoint">Set waypoint at CT crosshair</button>
 <label>Native corridor <select id="guide-corridor"><option value="1">1 mm</option><option value="2" selected>2 mm</option><option value="3">3 mm</option><option value="4">4 mm</option></select></label>
 <div id="guide-selection" style="font-size:12px;overflow-wrap:anywhere"></div><button id="guide-preview">Preview guided candidate</button><button id="guide-clear">Discard guided candidate</button><button id="guide-export">Export source-linked proposal</button>
 <small>Amber = original interval; pink = proposed route. New face contacts with fixed graph withhold the candidate.</small><div id="guide-status" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere"></div>
 <details style="border-top:1px solid #444;padding:6px 0"><summary><strong>Reviewed route revision · A5.6</strong></summary>
 <div style="display:flex;flex-direction:column;gap:6px;padding-top:6px"><small>Keep a reviewed route as a separate source-bound package. The original mask and graph remain unchanged; reopening requires the exact original CT and mask. If no graph is loaded, its archived extraction recipe is replayed and the graph hash must match. No patient-identifying notes.</small>
 <label><input id="review-route-ack" type="checkbox"> I reviewed the proposed route on native CT and want to retain it for further review.</label>
 <label>Optional review note <textarea id="review-route-note" maxlength="500" rows="2" placeholder="Non-identifying geometry review note"></textarea></label>
 <button id="review-route-retain">Retain &amp; recertify graph invariants</button><button id="review-route-export">Export retained revision JSON</button><button id="review-route-prepare">Prepare retained revision for replay</button>
 <label>Local revision JSON <textarea id="review-route-json" rows="4" placeholder="Paste an exported reviewed route revision"></textarea></label>
 <button id="review-route-reopen">Reopen exact-source revision</button><button id="review-route-compare">Compare retained route with pasted revision</button><button id="review-route-agreement-export">Export agreement receipt</button><button id="review-route-discard">Clear retained revision</button>
 <div id="review-route-status" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere"></div></div></details>
 <details style="border-top:1px solid #444;padding:6px 0"><summary><strong>Joint route &amp; junction editing · A5.6b</strong></summary>
 <div style="display:flex;flex-direction:column;gap:6px;padding-top:6px"><small>Use the existing branch start/end anchors, then mouse-select 2–6 foreground waypoints in order. Or select a non-root junction below and click its new native CT location. All incident routes must pass a joint topology check.</small>
 <button id="joint-add">Add waypoint at CT crosshair</button><button id="joint-pop">Remove last waypoint</button><div id="joint-points" style="font-size:12px;overflow-wrap:anywhere"></div>
 <button id="joint-preview">Preview ordered waypoint route</button><label>Junction arm length <select id="joint-arm"><option>4</option><option selected>6</option><option>8</option><option>10</option></select> mm</label>
 <button id="joint-move">Preview junction relocation to crosshair</button>
 <label><input id="joint-ack" type="checkbox"> I reviewed the candidate in native CT.</label><label>Optional non-identifying note <textarea id="joint-note" maxlength="500" rows="2"></textarea></label>
 <button id="joint-retain">Retain joint candidate</button><button id="joint-export">Export retained joint JSON</button><button id="joint-prepare">Prepare retained receipt for replay</button><label>Reviewed joint receipt <textarea id="joint-json" rows="3"></textarea></label><button id="joint-reopen">Reopen on exact original graph</button><button id="joint-clear">Clear joint preview</button>
 <small>Amber = source path; pink = proposed path. Review only; no mask or source graph changes.</small><div id="joint-status" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere"></div></div></details>
 <label>Junction <select id="junction-select"></select></label><button id="junction-jump">Center CT on junction</button><button id="junction-audit">Audit junction directions</button><button id="junction-export">Export junction audit</button><div id="junction-status" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere"></div>
 </div></details><button id="graph-export">Export candidate graph JSON</button><button id="graph-report-export">Export graph audit JSON</button>
 </div></details>
 <details id="draft-gap" style="width:100%;border-top:1px solid #444;padding:8px 0"><summary><strong>HU-constrained gap repair</strong></summary>
 <div style="display:flex;flex-direction:column;gap:7px;padding-top:8px"><small>Choose two occupied anchors in different components of the active tubular label. Preview a bounded, one-voxel-wide path; verify on CT before committing.</small>
 <button id="repair-a">Set anchor A at crosshair</button><button id="repair-b">Set anchor B at crosshair</button><button id="repair-clear">Clear anchors</button><div id="repair-anchors" style="font-size:12px"></div>
 <label>Minimum HU <input id="repair-min" type="number" min="-2000" max="10000" placeholder="Required"></label><label>Maximum HU <input id="repair-max" type="number" min="-2000" max="10000" placeholder="Required"></label><label>Maximum path (mm) <input id="repair-limit" type="number" min="1" max="25" value="12"></label>
 <button id="repair-preview">Preview gap repair</button><button id="repair-apply">Apply gap proposal</button><button id="repair-cancel">Cancel gap proposal</button><button id="repair-export">Export pending repair audit</button><div id="repair-status" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere"></div></div></details>
 <details id="draft-network" style="width:100%;border-top:1px solid #444;padding:8px 0"><summary><strong>Integrated anatomical network review</strong></summary>
 <div style="display:flex;flex-direction:column;gap:7px;padding-top:8px"><small>Compare current airway, artery and vein drafts in their common native CT frame. Candidate geometry only; no automatic classification or connection.</small>
 <label><input id="network-overlay" type="checkbox"> Show all current network graphs on CT</label>
 <div style="display:flex;flex-wrap:wrap;gap:10px;font-size:12px"><span style="color:#e1c582">Airway</span><span style="color:#e67d73">Artery</span><span style="color:#86b4da">Vein</span></div>
 <canvas id="network-canvas" width="360" height="250" style="width:100%;background:#151b20;border-radius:4px" aria-label="Joint native RAS network projection"></canvas>
 <label>Joint orbit <input id="network-orbit" type="range" min="-180" max="180" value="0"></label>
 <label>Proximity review radius (mm) <input id="network-radius" type="number" min=".5" max="10" step=".5" value="2"></label>
 <button id="network-audit">Audit current networks</button><button id="network-export">Export reconciliation JSON</button>
 <div id="network-report" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere"></div>
 <label>Review finding <select id="network-finding"></select></label><button id="network-jump">Center CT on finding</button>
 </div></details>
 <details id="draft-case-bundle" style="width:100%;border-top:1px solid #444;padding:8px 0"><summary><strong>Multi-label case revision & restore</strong></summary>
 <div style="display:flex;flex-direction:column;gap:7px;padding-top:8px"><small>Export all loaded label patches as one verified bundle. Reopen the exact CT and exact base masks (same label set) to restore. The bundle contains derived mask edits, not CT, base masks, meshes or graphs. Handle files as research data.</small>
 <label>Case revision name <input id="bundle-name" maxlength="80" placeholder="e.g. Reviewed segmentation"></label><button id="bundle-export">Export case revision bundle</button>
 <label>Import case revision bundle <input id="bundle-import" type="file" accept=".json,application/json"></label>
 <button id="bundle-apply">Restore all labels</button><button id="bundle-cancel">Cancel case restore</button>
 <div id="bundle-report" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere"></div>
 </div></details>
 <details id="draft-case-receipt" style="width:100%;border-top:1px solid #444;padding:8px 0"><summary><strong>Case revision receipt</strong></summary>
 <div style="display:flex;flex-direction:column;gap:7px;padding-top:8px"><small>Exact packed-mask hashes for all currently loaded labels, with current candidate graph receipts. No CT or mask bytes are saved by this receipt; not a whole-case backup.</small><button id="case-receipt-build">Fingerprint loaded anatomy</button><button id="case-receipt-export">Export case receipt JSON</button><div id="case-receipt-status" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere"></div></div></details>
 <details id="draft-native-twin" style="width:100%;border-top:1px solid #444;padding:8px 0"><summary><strong>Living native anatomy · DT.08.6-C</strong></summary>
 <div style="display:flex;flex-direction:column;gap:7px;padding-top:8px">
 <small>Rebuild all loaded label revisions in native RAS. Motion requires the exact paired inspiration/expiration CTs and displacement field. Research preview only.</small>
 <label>Reconstruction sampling <select id="twin-stride"><option value="1">Native · motion eligible</option><option value="2">2× blocks · static review</option><option value="4">4× blocks · static review</option><option value="8">8× blocks · static review</option></select></label>
 <button id="twin-build">Build native anatomy</button><button id="twin-fixture" hidden>Load synthetic contraction field</button><button id="twin-audit">Audit paired respiratory motion</button><button id="twin-clear">Clear twin</button><button id="twin-export">Export native twin audit</button>
 <label><input id="twin-stage" type="checkbox" checked> Show twin in main 3D viewport</label>
 <canvas id="twin-canvas" width="360" height="290" style="width:100%;background:#151b20;border-radius:4px" aria-label="Native multi-label candidate anatomy"></canvas>
 <div id="twin-labels" style="display:flex;flex-wrap:wrap;gap:8px"></div>
 <label><input id="twin-graphs" type="checkbox" checked> Candidate centerlines</label>
 <label>Surface opacity <input id="twin-opacity" type="range" min="0.1" max="1" step=".05" value=".65"></label>
 <label>Orbit <input id="twin-yaw" type="range" min="-180" max="180" value="0"></label><label>Tilt <input id="twin-pitch" type="range" min="-80" max="80" value="0"></label>
 <label>Audited phase <input id="twin-phase" type="range" min="0" max="4" step="1" value="0"></label><button id="twin-play">Play audited phases</button>
 <div id="twin-phase-report" role="status" style="font-size:12px;white-space:pre-wrap"></div>
 <details id="twin-verification" open><summary><strong>Integrated verification · DT.08.7-A</strong></summary>
 <small>Optional independently segmented expiration masks: select the existing source-bound mask manifest JSON and raw binary mask together. Repeat per structure. Audit paired motion to calculate sampled pullback agreement.</small>
 <label>Expiration manifest + raw mask <input id="twin-target-files" type="file" multiple accept=".json,.bin,.raw,.mask,application/octet-stream"></label>
 <button id="twin-target-fixture" hidden>Prepare synthetic expiration reference masks</button><button id="twin-target-clear">Clear expiration masks</button>
 <div id="twin-target-status" role="status" style="font-size:12px;white-space:pre-wrap">No expiration masks loaded.</div>
 <div id="twin-qa" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere"></div>
 <details open><summary><strong>Mesh contact audit · A4.1</strong></summary>
 <small>Test actual triangle pairs, not only voxel contact. Fixed or sampled motion phases; no continuous collision or solid-volume containment claim.</small>
 <label>Contact audit scope <select id="twin-contact-mode"><option value="sampled">All accepted sampled phases</option><option value="fixed">Fixed geometry only</option></select></label>
 <button id="twin-contact-run">Audit mesh contacts</button><button id="twin-contact-export">Export contact audit</button>
 <div id="twin-contact-report" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere">Build a native preview first.</div>
 <label>Contact finding <select id="twin-contact-finding" style="max-width:100%"><option value="">No selected finding</option></select></label><div id="twin-contact-detail" role="status" style="font-size:12px;white-space:pre-wrap"></div>
 </details>
 <details><summary><strong>Paired registration landmarks · A5.1</strong></summary>
 <small>Use separately annotated fixed and expiration RAS-mm point pairs. Target registration errors are descriptive, not clinical acceptance thresholds. No identifiers. Data remain local.</small>
 <button id="twin-paired-annotation">Open paired CT annotation</button><button id="twin-landmark-export">Export landmark JSON</button><button id="twin-landmark-template">Prepare landmark JSON template</button><button id="twin-landmark-fixture" hidden>Prepare manufactured landmark pairs</button>
 <label>Registration landmark JSON <textarea id="twin-landmark-json" rows="4" style="width:100%;font-family:monospace" placeholder="Optional source-bound point pairs"></textarea></label>
 <div id="twin-landmark-status" role="status" style="font-size:12px;white-space:pre-wrap"></div>
 </details>
 <details><summary><strong>Native tiled anatomy · A5.4</strong></summary><div style="display:flex;flex-direction:column;gap:6px;min-width:0;overflow-wrap:anywhere">
 <small>Active label · fixed native resolution, 16³ owned cubes per tile, exact shared lattice edges. No artificial mesh caps or downsampling. Use small interactive batches or the local Node runner for larger masks.</small>
 <button id="tile-plan">Prepare native tile inventory</button><div id="tile-status" role="status" style="font-size:12px;white-space:pre-wrap">Prepare the active label inventory first.</div>
 <label>Tile number <input id="tile-number" type="number" min="1" value="1" step="1"></label>
 <label><input id="tile-contacts" type="checkbox"> Audit fixed self-contact and owned neighboring tiles</label>
 <button id="tile-page">Audit selected tile</button><button id="tile-prev">Previous tile</button><button id="tile-next">Next tile</button><button id="tile-batch">Audit all small inventory (≤64 tiles)</button>
 <canvas id="tile-canvas" width="430" height="270" style="width:100%;background:#151b20;border-radius:6px" aria-label="Current native tile surface"></canvas>
 <div id="tile-detail" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere"></div>
 <div id="tile-coverage" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere"></div>
 <button id="tile-export-page">Export tile geometry + receipt</button><button id="tile-export-index">Export coverage bundle</button><button id="tile-prepare-verify">Prepare coverage verification</button><label style="display:grid;gap:4px;min-width:0">Tile coverage bundle JSON <textarea id="tile-verify-text" rows="3" style="width:100%;min-width:0;box-sizing:border-box;font-family:monospace" placeholder="Paste exported tile coverage bundle"></textarea></label><button id="tile-verify">Verify pasted tile coverage</button><div id="tile-verify-status" role="status" style="font-size:12px"></div>
 <button id="tile-export-plan">Export offline plan JSON</button><button id="tile-export-mask">Export local packed mask</button>
 <small>For a larger case, keep both local exports together. Run <a href="https://github.com/Baraka124/PulmoSIMU/blob/main/docs/PULMOSIMU_NATIVE_TILE_RUNNER.md" target="_blank" rel="noopener">the offline Node runner</a> on an authorized local computer; optional contact audit. Exported masks are sensitive research data: do not upload them to unapproved services. Complete coverage does not establish anatomy accuracy or motion validity.</small>
 </div></details>
 <details><summary><strong>Integrated native QA · A5.7</strong></summary>
 <small>All loaded labels; exact native lattice edge/vertex links, occupied tile-pair contact checks, optional phase reconciliation. Interactive limits: 64 active tiles and 120,000 triangles; contact budgets can also withhold coverage. Candidate findings require review, never clinical acceptance.</small>
 <label>Scope <select id="qa57-mode"><option value="static">Fixed native labels</option><option value="sampled">Fixed + current native preview phases</option></select></label>
 <button id="qa57-run">Audit integrated native QA</button><button id="qa57-export" disabled>Export integrated QA receipt</button>
 <div id="qa57-report" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere">Load a CT and create label drafts.</div>
 <button id="qa57-prepare" disabled>Prepare integrated QA receipt</button>
 <label>Receipt JSON <textarea id="qa57-paste" rows="3" style="width:100%;font-family:monospace" placeholder="Paste an exported integrated QA receipt"></textarea></label>
 <button id="qa57-verify">Verify integrated QA against current inputs</button><div id="qa57-integrity" role="status" style="font-size:12px;overflow-wrap:anywhere"></div>
 </details>
 <details open><summary><strong>Hydraulic geometry · B1</strong></summary>
 <small>Fixed native CT only. Tangent-normal lumen cross-sections, two sampling resolutions and area-equivalent radii. Not a flow or resistance simulation.</small>
 <button id="twin-hydraulic-run">Audit hydraulic geometry</button><button id="twin-hydraulic-export">Export hydraulic geometry</button><div style="display:flex;flex-wrap:wrap;gap:6px"><button id="twin-hydraulic-first">Audit first 8-edge page</button><button id="twin-hydraulic-prev">Previous page</button><button id="twin-hydraulic-next">Next page</button><button id="twin-hydraulic-index">Export page coverage index</button></div><div id="twin-hydraulic-coverage" role="status" style="font-size:12px;white-space:pre-wrap">Page mode reviews eligible graph edges in batches; retain individual receipts.</div>
 <div id="twin-hydraulic-report" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere">Build a native preview with an aligned tubular graph first.</div>
 <label>Hydraulic branch <select id="twin-hydraulic-branch" style="max-width:100%"><option value="">No selected branch</option></select></label>
 <div id="twin-hydraulic-detail" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere"></div>
 <label>Section station <select id="twin-hydraulic-station"><option value="">No selected station</option></select></label><button id="twin-hydraulic-center">Center fixed CT on section</button><button id="twin-hydraulic-inspect">Inspect oblique section</button><div id="twin-section-status" role="status" style="font-size:12px"></div><p><a href="./dt08-terminal-reference.html" target="_blank" rel="noopener">Manufactured terminal &amp; compartment coupling · B2</a> · <a href="./dt08-boundary-reference.html" target="_blank" rel="noopener">Manufactured boundary physics · B3</a> · <a href="./dt08-transient-reference.html" target="_blank" rel="noopener">Transient network reference · B4</a> · <a href="./dt08-reciprocal-reference.html" target="_blank" rel="noopener">Reciprocal compartment reference · B4.1</a> · <a href="./dt08-regional-reference.html" target="_blank" rel="noopener">Regional circulation reference · B4.2</a> · <a href="./dt08-regional-playback.html" target="_blank" rel="noopener">Synchronized regional reference · B4.3</a></p>
 </details>
 <details open><summary><strong>Integrated evidence · A5.1</strong></summary>
 <button id="twin-evidence-export">Export integrated evidence</button><button id="twin-evidence-text">Prepare current audit JSON</button>
 <label>Verify audit JSON text <textarea id="twin-receipt-text" rows="4" style="width:100%;font-family:monospace" placeholder="Paste an exported receipt here"></textarea></label>
 <button id="twin-receipt-verify">Verify pasted audit</button>
 <label>Verify exported audit JSON <input id="twin-receipt-file" type="file" accept=".json,application/json"></label><div id="twin-receipt-status" role="status" style="font-size:12px;overflow-wrap:anywhere"></div>
 </details>
 </details>
 <div id="twin-status" role="status" style="font-size:12px;white-space:pre-wrap;overflow-wrap:anywhere">Load CT and build label drafts.</div>
 <small>Not registered to a source GLB. No measured respiratory timing, ventilation, perfusion or tissue mechanics is assigned to this anatomy. <a href="./dt08-living-reference.html" target="_blank" rel="noopener">Independent manufactured reference physiology</a>.</small>
 </div></details>
 <div id="draft-advanced-status" style="width:100%;white-space:pre-wrap;overflow-wrap:anywhere" role="status"></div>
 <small id="draft-hint" role="status"></small>`;
 $('seg-metrics').before(panel);
 const mode=$('draft-mode'),hint=$('draft-hint'),axes={axial:[0,1],coronal:[0,2],sagittal:[1,2]};
 let bound=null,stroke=null,undo=[],redo=[],raf=0,vertices=[],polygonPlane=null,polygonCross=null,exclude=[],draftCloud=null,firstContour=null,job=null,surfaceMesh=null,surfaceData=null,pointKey=null,revisionKey='';
 const history=new WeakMap(),revParent=new WeakMap(),revs=PulmoSegRevisions.localStore(),revAllowed=new URLSearchParams(location.search).get('referenceEmbed')!=='1';
 let revScope=null,revRows=[],revLoaded=false,revBusy=false,revLoadSeq=0,revComparison=false,revBound=undefined,revAffine=null;
 const revStatus=message=>{$('rev-status').textContent=message;};
 $('draft-revisions').hidden=!revAllowed;
 function revisionOptions(preferred){const select=$('rev-list'),id=preferred||select.value;select.replaceChildren();if(!revRows.length){const o=document.createElement('option');o.textContent='No saved revisions for this label';o.value='';select.append(o);}for(const r of revRows){const o=document.createElement('option');o.value=r.id;o.textContent=r.name+' · '+new Date(r.created_at).toLocaleString()+' · '+r.voxel_count.toLocaleString()+' vox';select.append(o);}if(revRows.some(r=>r.id===id))select.value=id;}
 async function revisionRefresh(preferred){const seq=++revLoadSeq,scope=revScope;if(!scope)return;try{const rows=await revs.list(scope);if(seq!==revLoadSeq||scope!==revScope)return;revRows=rows;revLoaded=true;revisionOptions(preferred);if(!preferred)revStatus(rows.length?rows.length+' saved revisions for this exact source label.':'No saved revisions for this label. Save the current draft explicitly.');sync();}catch(e){if(seq===revLoadSeq){revLoaded=false;revStatus('Local storage unavailable: '+e.message);sync();}}}
 function revisionSync(pending,locked){if(!revAllowed)return;
  if(revBound!==seg){revBound=seg;revScope=null;revAffine=null;revRows=[];revLoaded=false;revComparison=false;revLoadSeq++;revisionOptions();if(seg){try{revAffine=currentStudy().spatial.voxel_to_ras_mm;revScope=PulmoSegRevisions.scope(seg,revAffine);revStatus('Finding saved revisions for this exact source label…');revisionRefresh();}catch(e){revStatus(e.message);}}else revStatus('Load a CT and matching base label to access revisions.');}
  const available=!!revScope&&revLoaded&&!pending,selected=available&&revRows.some(r=>r.id===$('rev-list').value);
  for(const id of ['rev-name','rev-save','rev-import'])$(id).disabled=!available;
  for(const id of ['rev-list','rev-compare','rev-export','rev-delete'])$(id).disabled=!selected;
  $('rev-restore').disabled=!selected||locked;
  $('rev-clear').disabled=pending||revBusy;
 }
 function revisionContext(){if(!revAllowed||!seg||!revScope||!revLoaded||stroke||vertices.length||firstContour||job||revBusy)throw Error('Finish the current proposal first');return {seg,affine:revAffine,scope:revScope,version:seg.version(),volume:state.volume,id:$('rev-list').value};}
 function revisionGuard(c){if(seg!==c.seg||state.volume!==c.volume||revScope!==c.scope||seg.version()!==c.version||stroke||vertices.length||firstContour||job)throw Error('Study or draft changed; operation canceled');}
 async function revisionAction(fn){let c;try{c=revisionContext();revBusy=true;sync();await fn(c);}catch(e){revStatus('Revision operation: '+e.message);}finally{revBusy=false;sync();}}
 function comparisonText(m){return 'Saved → current draft · '+m.saved_voxels.toLocaleString()+' → '+m.current_voxels.toLocaleString()+' voxels\n'+m.saved_ml.toFixed(3)+' → '+m.current_ml.toFixed(3)+' mL · Δ '+m.delta_ml.toFixed(3)+' mL\n+'+m.added_since_saved.toLocaleString()+' / −'+m.removed_since_saved.toLocaleString()+' voxels since saved · Dice '+(m.dice===null?'undefined':m.dice.toFixed(4))+' (agreement, not clinical accuracy).';}
 async function selectedRevision(c){const r=await revs.get(c.id);revisionGuard(c);if(!r)throw Error('Saved revision no longer exists');const verified=await PulmoSegRevisions.verify(r,c.seg,c.affine);revisionGuard(c);return {r,...verified};}
 $('rev-save').onclick=()=>revisionAction(async c=>{const r=await PulmoSegRevisions.capture(c.seg,c.affine,$('rev-name').value,revParent.get(c.seg)||null);revisionGuard(c);await revs.put(r);revisionGuard(c);revParent.set(c.seg,r.id);await revisionRefresh(r.id);revComparison=false;revStatus('Saved locally · '+r.name+' · '+r.voxel_count.toLocaleString()+' voxels · '+r.id.slice(0,12)+'. Export a JSON copy for portable recovery.');});
 $('rev-compare').onclick=()=>revisionAction(async c=>{const {r,metrics}=await selectedRevision(c);revComparison=true;revStatus(r.name+'\n'+comparisonText(metrics));});
 $('rev-restore').onclick=()=>revisionAction(async c=>{const {r,plan,metrics}=await selectedRevision(c);if(c.seg.isLocked())throw Error('Unlock label before restoring');if(!plan.size){revParent.set(c.seg,r.id);revStatus('Current draft already matches this revision.');return;}stroke={points:plan,packed:plan,revisionId:r.id,revisionName:r.name,drag:null,volume:state.volume,cross:state.cross.slice()};revComparison=false;revStatus('Restore preview · '+plan.size.toLocaleString()+' changed voxels. Apply proposal to restore; Cancel retains the current draft.\n'+comparisonText(metrics));repaint();});
 $('rev-export').onclick=()=>revisionAction(async c=>{const {r}=await selectedRevision(c);download([JSON.stringify(r)+'\n'],'PulmoSIMU_'+c.seg.structure+'_revision_'+r.id.slice(0,16)+'.json','application/json');revStatus('Verified revision JSON exported · '+r.name+'. Exact CT and base mask still required.');});
 $('rev-import').onchange=e=>{const file=e.target.files?.[0];e.target.value='';if(!file)return;revisionAction(async c=>{if(file.size>PulmoSegRevisions.MAX_RECORD+1)throw Error('Revision exceeds 46 MiB');const r=JSON.parse(await file.text());revisionGuard(c);await PulmoSegRevisions.verify(r,c.seg,c.affine);revisionGuard(c);const added=await revs.put(r);revisionGuard(c);await revisionRefresh(r.id);revStatus((added?'Imported verified revision · ':'Revision already stored · ')+r.name+'. Current mask unchanged.');});};
 $('rev-delete').onclick=()=>revisionAction(async c=>{if(!confirm('Delete this saved revision from this browser? The current draft will not change.'))return;await revs.remove(c.id,c.scope);await revisionRefresh();revComparison=false;revStatus('Saved revision deleted. Current draft unchanged.');});
 $('rev-clear').onclick=async()=>{if(!revAllowed||revBusy||stroke||job||vertices.length||firstContour||!confirm('Delete ALL PulmoSIMU saved label revisions in this browser? Export needed revisions first. The current draft will not change.'))return;revBusy=true;sync();try{await revs.clearAll();await revisionRefresh();revStatus('All locally saved revisions removed. Current draft unchanged.');}catch(e){revStatus(e.message);}finally{revBusy=false;sync();}};
 $('rev-list').onchange=()=>{revComparison=false;revStatus('Select Compare or Preview restore. Current draft unchanged.');};
 const graphBook=new WeakMap(),landmarkBook=new WeakMap();let graphView=null,graphBound=null,caseReceipt=null;
 const graphStatus=msg=>{$('graph-report').textContent=msg;},caseStatus=msg=>{$('case-receipt-status').textContent=msg;};
 const tubular=()=>!!seg&&PulmoSegGraph.kinds.includes(seg.structure);
 function landmarks(){if(!seg)return {root:null,terminals:[]};if(!landmarkBook.has(seg))landmarkBook.set(seg,{root:null,terminals:[]});return landmarkBook.get(seg);}
 function currentGraph(label=seg){if(!label)return null;const g=graphBook.get(label);return g&&g.version===label.version()&&g.volume===state.volume?g:null;}
 function invalidateCase(msg='Loaded anatomy or graph receipt changed. Fingerprint again.'){if(caseReceipt){caseReceipt=null;caseStatus(msg);}}
 function invalidateGraph(){if(seg)graphBook.delete(seg);invalidateCase();graphStatus('Landmarks changed. Generate a new candidate graph.');sync();repaint();}
 function graphBranch(){const g=currentGraph();return g?.result.edges.find(e=>String(e.id)===$('graph-branch').value)||null;}
 function graphStageVisible(){return !!currentGraph()?.result.edges.length&&!state.model&&!surfaceData&&!$('task-segmentation').hidden;}
 function syncGraphStage(){const el=$('graph-stage-overlay'),show=graphStageVisible();if(el.hidden===show)drawGraph();}
 function drawGraph(){const sidebar=$('graph-canvas'),stage=$('graph-stage-canvas'),overlay=$('graph-stage-overlay'),g=currentGraph();overlay.hidden=!graphStageVisible();const canvases=[sidebar];if(!overlay.hidden){if(overlay.clientWidth>20&&overlay.clientHeight>20){stage.width=Math.min(1200,Math.round(overlay.clientWidth*1.5));stage.height=Math.min(900,Math.round(overlay.clientHeight*1.5));}canvases.push(stage);}
  if(!g||!g.result.edges.length){const ctx=sidebar.getContext('2d');ctx.clearRect(0,0,sidebar.width,sidebar.height);ctx.fillStyle='#aeb8bf';ctx.font='12px system-ui';ctx.fillText('No current graph candidate',12,22);$('graph-branch-info').textContent='';return;}
  const {nodes,edges}=g.result,chosen=graphBranch(),angle=Number($('graph-orbit').value)*Math.PI/180,ca=Math.cos(angle),sa=Math.sin(angle),project=p=>[p[0]*ca+p[1]*sa,-p[2]];let lo=[Infinity,Infinity],hi=[-Infinity,-Infinity];for(const e of edges)for(const p of e.ras_path_mm){const v=project(p);lo=lo.map((x,j)=>Math.min(x,v[j]));hi=hi.map((x,j)=>Math.max(x,v[j]));}
  const selectedIndex=chosen?Math.round((chosen.voxel_path.length-1)*Number($('graph-position').value)/100):0;
  for(const cv of canvases){const ctx=cv.getContext('2d'),large=cv===stage;ctx.clearRect(0,0,cv.width,cv.height);const margin=large?100:46,scale=Math.min((cv.width-margin)/Math.max(1,hi[0]-lo[0]),(cv.height-margin)/Math.max(1,hi[1]-lo[1])),map=p=>{const v=project(p);return [cv.width/2+(v[0]-(lo[0]+hi[0])/2)*scale,cv.height/2+(v[1]-(lo[1]+hi[1])/2)*scale];};
   for(const e of edges){ctx.strokeStyle=e===chosen?'#f0c37f':'#42c8b3';ctx.lineWidth=e===chosen?(large?5:3):(large?3:1.75);ctx.beginPath();e.ras_path_mm.forEach((p,i)=>{const [x,y]=map(p);if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y);});ctx.stroke();}
   for(const n of nodes){const [x,y]=map(n.ras_mm);ctx.fillStyle=n.role==='user-root'?'#f0c37f':n.degree>=3?'#dce4e9':'#42c8b3';ctx.beginPath();ctx.arc(x,y,n.role==='user-root'?(large?7:5):(large?4.5:3),0,2*Math.PI);ctx.fill();}
   ctx.fillStyle='#c2ccd1';ctx.font=(large?'16':'11')+'px system-ui';ctx.fillText('Native RAS · '+seg.structure+' · '+(g.result.report.schema.endsWith('/2')?'topology candidate':'candidate tree')+' (not validated)',12,large?24:14);
   if(chosen){const q=map(chosen.ras_path_mm[selectedIndex]);ctx.fillStyle='#fff';ctx.beginPath();ctx.arc(q[0],q[1],large?6:3.5,0,2*Math.PI);ctx.fill();}}
  if(chosen)$('graph-branch-info').textContent='Branch '+(chosen.id+1)+' · node '+chosen.from+' → '+chosen.to+'\nLength '+chosen.length_mm.toFixed(2)+' mm · mean background-center clearance '+chosen.clearance_center_mean_mm.toFixed(2)+' mm (not wall radius)\nPoint '+(selectedIndex+1)+' / '+chosen.voxel_path.length+' · voxel '+chosen.voxel_path[selectedIndex].join(', ');
 }
 let graphDrag=null;$('graph-stage-canvas').addEventListener('pointerdown',e=>{if(!graphStageVisible())return;graphDrag={x:e.clientX,angle:Number($('graph-orbit').value)};e.currentTarget.setPointerCapture(e.pointerId);});$('graph-stage-canvas').addEventListener('pointermove',e=>{if(!graphDrag||!graphStageVisible())return;const angle=graphDrag.angle+(e.clientX-graphDrag.x)*.7;$('graph-orbit').value=String((angle+540)%360-180);drawGraph();});for(const t of ['pointerup','pointercancel','lostpointercapture'])$('graph-stage-canvas').addEventListener(t,()=>{graphDrag=null;});
 if(typeof ResizeObserver!=='undefined')new ResizeObserver(()=>{if(graphStageVisible())drawGraph();}).observe($('three-stage'));
 function drawGraphSlice(plane,ctx,h){if($('network-overlay').checked&&!$('task-segmentation').hidden){drawNetworkSlice(plane,ctx,h);return;}if(!currentGraph()||!$('graph-overlay').checked||$('task-segmentation').hidden)return;const g=currentGraph().result,chosen=graphBranch(),[a,b]=axes[plane],c=3-a-b;for(const e of g.edges){ctx.fillStyle=e===chosen?'#fff1c8':'#36e8cd';for(const p of e.voxel_path){if(p[c]!==state.cross[c])continue;const y=plane==='axial'?p[b]:(1-p[b]/(state.volume.dims[2]-1))*(h-1);ctx.fillRect(p[a]-.5,y-.5,e===chosen?2:1.2,e===chosen?2:1.2);}}if(guided.result&&guided.graph===currentGraph()){for(const [path,color,size] of [[guided.result.original_voxel_path,'#ffb04e',3.3],[guided.result.candidate_voxel_path,'#ed72c6',2.2]]){ctx.fillStyle=color;for(const p of path){if(p[c]!==state.cross[c])continue;const y=plane==='axial'?p[b]:(1-p[b]/(state.volume.dims[2]-1))*(h-1);ctx.fillRect(p[a]-size/2,y-size/2,size,size);}}}if(joint.result&&joint.graph===currentGraph()){for(const edit of joint.result.edits)for(const [path,color,size] of [[edit.original_voxel_path,'#ffb04e',3.3],[edit.candidate_voxel_path,'#ed72c6',2.2]]){ctx.fillStyle=color;for(const p of path){if(p[c]!==state.cross[c])continue;const y=plane==='axial'?p[b]:(1-p[b]/(state.volume.dims[2]-1))*(h-1);ctx.fillRect(p[a]-size/2,y-size/2,size,size);}}}}
 function graphSummary(g){const r=g.report;if(r.schema.endsWith('/2'))return (r.topology_candidate_pass?'Topology candidate audit passed':'Topology candidate audit flagged')+' · simulation WITHHELD\n'+r.mask_voxels+' mask voxels · '+r.mask_components_6+' components · '+r.excluded_voxels+' excluded\nRoot → skeleton: '+r.root_component_voxels+' → '+r.skeleton_voxels+' voxels; Euler '+r.root_cubical_topology.euler+' → '+r.skeleton_cubical_topology.euler+'; cavities '+r.root_cubical_topology.cavities+' → '+r.skeleton_cubical_topology.cavities+'\nCubical loops '+r.cubical_loop_count+' · graph cycle rank '+r.graph_cycle_rank+' · '+r.graph_nodes+' nodes / '+r.graph_edges+' branches\nResidual plaquettes '+r.residual_plaquettes+' · unsupported diagonal contacts '+r.unsupported_diagonal_contacts+' · graph integrity '+(r.graph_integrity_pass?'PASS':'FLAG')+'\n'+r.findings.join('\n')+'\nConservative skeleton, not a validated anatomical centerline or wall radius.';return (r.graph_integrity_pass?'Candidate graph integrity passed':'Candidate graph integrity flagged')+' · simulation WITHHELD\n'+r.mask_voxels.toLocaleString()+' mask voxels · '+r.mask_components_6+' six-neighbour components\nRoot component '+r.root_component_voxels.toLocaleString()+' · excluded '+r.excluded_voxels.toLocaleString()+' voxels · cubical Euler '+r.root_cubical_topology.euler+'\n'+r.graph_nodes+' nodes · '+r.graph_edges+' branches · '+r.terminal_candidates+' terminal candidates · '+r.junction_candidates+' junction candidates\nPath length '+r.length_mm.toFixed(2)+' mm · root coverage '+(r.coverage_fraction*100).toFixed(1)+'% (heuristic)\nOutside mask '+r.outside_mask_points+' · non-face links '+r.non_face_links+' · duplicate links/parents '+r.duplicate_links_or_parents+'\n'+(r.findings.length?r.findings.join('\n')+'\n':'')+'Tree cycles are zero by construction, not an anatomical claim. No validated wall radii or physiological admission.';}
 let guided={graph:null,branch:null,start:null,end:null,waypoint:null,result:null,junction:null}; 
 function guideText(id,msg){$(id).textContent=msg;}
 function guideReset(g=currentGraph(),e=graphBranch()){guided={graph:g,branch:e?.id??null,start:null,end:null,waypoint:null,result:null,junction:null};guideText('guide-status','Select two ordered anchors and an exact foreground waypoint.');guideText('junction-status','Select a junction for source-linked direction screening.');}
 let reviewedRoute={graph:null,proposalBound:null,result:null,comparison:null};
 function reviewRouteStatus(msg){guideText('review-route-status',msg);}
 function reviewedSync(pending){const g=currentGraph(),valid=!!g&&g.result.report.graph_integrity_pass&&g.result.report.topology_candidate_pass!==false;
 if(reviewedRoute.graph!==g){reviewedRoute={graph:g,proposalBound:null,result:null,comparison:null};$('review-route-json').value='';$('review-route-note').value='';reviewRouteStatus('No retained revision. Generate a guided proposal or paste an exact-source revision.');}
 if(reviewedRoute.proposalBound!==guided.result){reviewedRoute.proposalBound=guided.result;$('review-route-ack').checked=false;$('review-route-note').value='';}
 const can=valid&&!pending&&guided.result?.status==='GUIDED_REVIEW_REQUIRED'&&guided.result.identity.session_revision===seg.version();$('review-route-ack').disabled=!can;$('review-route-note').disabled=!can;$('review-route-retain').disabled=!can||!$('review-route-ack').checked;
 const has=valid&&!pending&&!!reviewedRoute.result;for(const id of ['review-route-export','review-route-prepare','review-route-discard'])$(id).disabled=!has;const canReopen=tubular()&&(!g||valid)&&!pending;$('review-route-json').disabled=!canReopen;$('review-route-reopen').disabled=!canReopen||!$('review-route-json').value.trim();$('review-route-compare').disabled=!has||!$('review-route-json').value.trim();$('review-route-agreement-export').disabled=!has||!reviewedRoute.comparison;
 }
 $('review-route-ack').onchange=()=>sync();$('review-route-json').oninput=()=>reviewedSync(!!job||!!stroke||!!vertices.length||!!firstContour||revBusy||!!bundlePlan);
 function showReviewed(r,extra=''){const t=r.topology;reviewedRoute.result=r;reviewedRoute.comparison=null;reviewRouteStatus('RETAINED REVIEW CANDIDATE · '+r.revision_sha256.slice(0,16)+'\nDeclared and induced native face topology preserved.\nComponents '+t.before.connected_components+' → '+t.after.connected_components+' · cycle rank '+t.before.cycle_rank+' → '+t.after.cycle_rank+'\nNative induced cycle rank '+t.before.induced_cycle_rank+' → '+t.after.induced_cycle_rank+' · new face contacts '+t.new_extra_face_contacts+'\nSource graph and mask unchanged; anatomical/physiology admission WITHHELD.'+extra);sync();repaint();}
 $('review-route-retain').onclick=()=>{try{const input={...guideInput(),proposal:guided.result,reviewed:$('review-route-ack').checked,note:$('review-route-note').value},bound=reviewedRoute;launch('retainRoute',input,[input.mask.buffer],r=>{if(reviewedRoute===bound)showReviewed(r);},reviewRouteStatus);reviewRouteStatus('Replaying proposal and independently auditing graph topology…');}catch(e){reviewRouteStatus(e.message);}};
 $('review-route-export').onclick=()=>{const r=reviewedRoute.result;if(r&&reviewedRoute.graph===currentGraph())download([JSON.stringify(r,null,2)+'\n'],'PulmoSIMU_reviewed_route_'+r.revision_sha256.slice(0,12)+'.json','application/json');};
 $('review-route-prepare').onclick=()=>{if(reviewedRoute.result){$('review-route-json').value=JSON.stringify(reviewedRoute.result);reviewRouteStatus('Retained package prepared. Reopen to replay against exact current source.');sync();}};
 function parseRoute(){const x=$('review-route-json').value; if(x.length>8000000)throw Error('Revision exceeds 8 MB input limit');return JSON.parse(x);}
 $('review-route-reopen').onclick=()=>{try{const input={...guideInput(),revision:parseRoute()},bound=reviewedRoute;launch('reopenRoute',input,[input.mask.buffer],v=>{if(reviewedRoute!==bound)return;if(v.recovered_graph){graphBook.set(seg,{result:v.recovered_graph,version:seg.version(),volume:state.volume});const recipe=v.revision.source_graph_recipe;landmarkBook.set(seg,{root:recipe.root_voxel.slice(),terminals:recipe.terminal_voxels.map(p=>p.slice())});if(recipe.max_paths!==null)$('graph-budget').value=String(recipe.max_paths);invalidateCase();sync();}const s=v.revision.proposal.selection;$('graph-branch').value=String(s.branch_id);guideReset();guided.start=s.start_index;guided.end=s.end_index;guided.waypoint=s.waypoint_voxel.slice();guided.result=v.revision.proposal;$('guide-corridor').value=String(s.corridor_mm);guideText('guide-status','Reopened reviewed candidate · original graph unchanged.');showReviewed(v.revision,'\nExact source replay verified · archived session '+v.archived_session_revision+' / current '+v.current_session_revision+'.');drawGraph();},reviewRouteStatus);reviewRouteStatus('Replaying archived route against the exact current source…');}catch(e){reviewRouteStatus(e.message);}};
 $('review-route-compare').onclick=()=>{try{const input={...guideInput(),first:reviewedRoute.result,second:parseRoute()},bound=reviewedRoute;reviewedRoute.comparison=null;launch('compareRoutes',input,[input.mask.buffer],r=>{if(reviewedRoute!==bound)return;reviewedRoute.comparison=r;reviewRouteStatus('DESCRIPTIVE ROUTE AGREEMENT ONLY\nNative point Dice '+(100*r.voxel_center_dice).toFixed(2)+'% · mean symmetric vertex distance '+r.symmetric_mean_vertex_distance_mm.toFixed(3)+' mm\nP95 '+r.symmetric_p95_vertex_distance_mm.toFixed(3)+' mm · max '+r.symmetric_max_vertex_distance_mm.toFixed(3)+' mm\nIndependent reviewer status not verified. Simulation WITHHELD.');sync();},reviewRouteStatus);reviewRouteStatus('Replaying both exact-source packages…');}catch(e){reviewRouteStatus(e.message);}};
 $('review-route-agreement-export').onclick=()=>{const r=reviewedRoute.comparison;if(r&&reviewedRoute.graph===currentGraph())download([JSON.stringify(r,null,2)+'\n'],'PulmoSIMU_route_agreement_'+r.receipt_sha256.slice(0,12)+'.json','application/json');};
 $('review-route-discard').onclick=()=>{reviewedRoute.result=null;reviewedRoute.comparison=null;reviewRouteStatus('Retained session revision cleared. Exported packages remain separate.');sync();};
 let joint={graph:null,branch:null,points:[],result:null,retained:null};
 function jointStatus(m){guideText('joint-status',m);}
 function jointReset(g=currentGraph(),e=graphBranch()){joint={graph:g,branch:e?.id??null,points:[],result:null,retained:null};$('joint-ack').checked=false;$('joint-note').value='';$('joint-json').value='';jointStatus('Select ordered waypoints or relocate a non-root junction.');}
 function jointInvalidate(){joint.result=null;joint.retained=null;$('joint-ack').checked=false;$('joint-note').value='';}
 function jointSync(pending){const g=currentGraph(),e=graphBranch();if(joint.graph!==g||joint.branch!==(e?.id??null))jointReset(g,e);const valid=!!g&&g.result.report.graph_integrity_pass&&g.result.report.topology_candidate_pass!==false&&!pending,branch=valid&&!!e&&e.from!==e.to; $('joint-points').textContent=joint.points.length?joint.points.map((p,i)=>(i+1)+': '+p.join(', ')).join(' · '):'No waypoints selected';
 $('joint-add').disabled=!branch||joint.points.length>=6;$('joint-pop').disabled=!branch||!joint.points.length;$('joint-preview').disabled=!branch||joint.points.length<2||guided.start===null||guided.end===null||guided.end-guided.start<2;
 const j=valid&&g.result.nodes.find(n=>String(n.id)===$('junction-select').value&&n.degree>=3&&n.role!=='user-root');$('joint-arm').disabled=!j;$('joint-move').disabled=!j;
 $('joint-ack').disabled=!valid||!joint.result;$('joint-note').disabled=!valid||!joint.result;$('joint-retain').disabled=!valid||!joint.result||!$('joint-ack').checked;$('joint-export').disabled=!valid||!joint.retained;$('joint-prepare').disabled=!valid||!joint.retained;$('joint-json').disabled=!valid;$('joint-reopen').disabled=!valid||!$('joint-json').value.trim();$('joint-clear').disabled=!valid;
 }
 function showJoint(r){joint.result=r;const t=r.topology;jointStatus(r.status+'\n'+r.edits.map(e=>'Branch '+(e.branch_id+1)+': '+e.original_length_mm.toFixed(2)+' → '+e.candidate_length_mm.toFixed(2)+' mm').join('\n')+'\nComponents '+t.before.connected_components+' → '+t.after.connected_components+' · induced cycles '+t.before.induced_cycle_rank+' → '+t.after.induced_cycle_rank+' · new contacts '+t.new_extra_face_contacts+'\nSource graph and mask unchanged · simulation WITHHELD.');sync();repaint();}
 $('joint-add').onclick=()=>{if(!seg?.at(state.cross)){jointStatus('Waypoint must be foreground.');return;}if(joint.points.some(p=>p.every((v,k)=>v===state.cross[k]))){jointStatus('Choose a distinct waypoint.');return;}joint.points.push(state.cross.slice());jointInvalidate();jointStatus('Waypoint added. Preview ordered route.');sync();repaint();};
 $('joint-pop').onclick=()=>{joint.points.pop();jointInvalidate();jointStatus('Waypoint removed.');sync();repaint();};
 function jointPreview(mode){try{const input={...guideInput(),mode,corridorMm:Number($('guide-corridor').value),branchId:guided.branch,startIndex:guided.start,endIndex:guided.end,waypoints:joint.points.map(p=>p.slice()),nodeId:Number($('junction-select').value),targetVoxel:state.cross.slice(),armMm:Number($('joint-arm').value)},bound=joint;jointInvalidate();launch('jointPreview',input,[input.mask.buffer],r=>{if(joint===bound)showJoint(r);},jointStatus);jointStatus('Solving bounded joint candidate locally…');}catch(e){jointStatus(e.message);}}
 $('joint-preview').onclick=()=>jointPreview('waypoints');$('joint-move').onclick=()=>jointPreview('junction');$('joint-clear').onclick=()=>{jointReset();sync();repaint();};$('joint-ack').onchange=()=>sync();$('joint-json').oninput=()=>jointSync(!!job||!!stroke||!!vertices.length||!!firstContour||revBusy||!!bundlePlan);
 $('joint-retain').onclick=()=>{try{const input={...guideInput(),proposal:joint.result,reviewed:$('joint-ack').checked,note:$('joint-note').value},bound=joint;launch('jointRetain',input,[input.mask.buffer],r=>{if(joint!==bound)return;joint.retained=r;jointStatus('RETAINED JOINT REVIEW CANDIDATE · '+r.revision_sha256.slice(0,16)+'\nExact canonical replay and native topology verified. Source unchanged.');sync();},jointStatus);jointStatus('Replaying joint proposal…');}catch(e){jointStatus(e.message);}};
 $('joint-export').onclick=()=>{if(joint.retained&&joint.graph===currentGraph())download([JSON.stringify(joint.retained,null,2)+'\n'],'PulmoSIMU_joint_'+joint.retained.revision_sha256.slice(0,12)+'.json','application/json');};
 $('joint-prepare').onclick=()=>{if(joint.retained){$('joint-json').value=JSON.stringify(joint.retained);sync();}};
 $('joint-reopen').onclick=()=>{try{const raw=$('joint-json').value;if(raw.length>8000000)throw Error('Receipt exceeds 8 MB');const input={...guideInput(),revision:JSON.parse(raw)},bound=joint;launch('jointReopen',input,[input.mask.buffer],r=>{if(joint!==bound)return;joint.retained=r;showJoint(r.proposal);jointStatus('EXACT SOURCE JOINT REPLAY VERIFIED · '+r.revision_sha256.slice(0,16)+'\nSource unchanged; simulation WITHHELD.');sync();},jointStatus);}catch(e){jointStatus(e.message);}};
 function guideSync(pending){const g=currentGraph(),e=graphBranch(),changed=guided.graph!==g,valid=!!g&&g.result.report.graph_integrity_pass&&g.result.report.topology_candidate_pass!==false;if(changed||guided.branch!==(e?.id??null))guideReset(g,e);if(changed){$('junction-select').replaceChildren();if(g)for(const n of g.result.nodes.filter(n=>n.degree>=3)){const o=document.createElement('option');o.value=n.id;o.textContent='Node '+(n.id+1)+' · degree '+n.degree;$('junction-select').append(o);}}
 const enabled=valid&&!pending&&!!e&&e.from!==e.to;for(const id of ['guide-start','guide-end','guide-waypoint','guide-corridor'])$(id).disabled=!enabled;
 $('guide-preview').disabled=!enabled||guided.start===null||guided.end===null||guided.end-guided.start<2||!guided.waypoint;$('guide-clear').disabled=!enabled;$('guide-export').disabled=!valid||pending||!guided.result;
 const j=valid&&!pending&&$('junction-select').options.length>0;for(const id of ['junction-select','junction-jump','junction-audit'])$(id).disabled=!j;$('junction-export').disabled=!j||!guided.junction;
 guideText('guide-selection','Start: '+(guided.start??'—')+' · End: '+(guided.end??'—')+' · Waypoint: '+(guided.waypoint?.join(', ')??'—')+' · Branch indices 0–'+(e?e.voxel_path.length-1:'—'));reviewedSync(pending);jointSync(pending);
 }
 function guideInput(){const mask=seg.packedMask();return {dims:seg.dims,affine:currentStudy().spatial.voxel_to_ras_mm,structure:seg.structure,ctSha:seg.ctSha,baseSha:seg.digest,version:seg.version(),mask,graph:currentGraph()?.result??null};}
 function setGuide(which){const e=graphBranch();if(!e)return;jointInvalidate();guided[which]=Math.round((e.voxel_path.length-1)*Number($('graph-position').value)/100);guided.result=null;guideText('guide-status','Selection updated. Preview a new correction.');sync();repaint();}
 $('guide-start').onclick=()=>setGuide('start');$('guide-end').onclick=()=>setGuide('end');
 $('guide-waypoint').onclick=()=>{if(!seg?.at(state.cross)){guideText('guide-status','Waypoint must be inside the current lumen mask.');return;}guided.waypoint=state.cross.slice();guided.result=null;guideText('guide-status','Waypoint selected. Preview a new correction.');sync();repaint();};
 $('guide-corridor').onchange=()=>{jointInvalidate();guided.result=null;guideText('guide-status','Corridor changed. Preview a new correction.');sync();repaint();};
 $('guide-clear').onclick=()=>{guideReset();sync();repaint();};
 $('guide-preview').onclick=()=>{try{const input={...guideInput(),branchId:guided.branch,startIndex:guided.start,endIndex:guided.end,waypoint:guided.waypoint,corridorMm:Number($('guide-corridor').value)},bound=guided;guided.result=null;launch('guide',input,[input.mask.buffer],r=>{if(guided!==bound)return;guided.result=r;const m=r.metrics;guideText('guide-status',r.status+'\nNative length '+m.original.length_mm.toFixed(2)+' → '+m.candidate.length_mm.toFixed(2)+' mm\nClipped center clearance (mean) '+m.original.bounded_center_clearance_mean_mm.toFixed(2)+' → '+m.candidate.bounded_center_clearance_mean_mm.toFixed(2)+' mm\nMaximum deviation '+m.max_center_deviation_mm.toFixed(2)+' mm · new face contacts '+m.new_extra_face_contacts+'\nSource graph and mask unchanged · simulation WITHHELD.');sync();repaint();},m=>guideText('guide-status',m));guideText('guide-status','Computing bounded route locally…');}catch(e){guideText('guide-status',e.message);}};
 $('guide-export').onclick=()=>{if(guided.result&&guided.graph===currentGraph())download([JSON.stringify(guided.result,null,2)+'\n'],'PulmoSIMU_guided_'+guided.result.receipt_sha256.slice(0,12)+'.json','application/json');};
 $('junction-select').onchange=()=>{guided.junction=null;guideText('junction-status','Selection changed; audit the selected junction.');sync();};
 $('junction-jump').onclick=()=>{const n=currentGraph()?.result.nodes.find(n=>String(n.id)===$('junction-select').value);if(n){state.cross=n.voxel.slice();renderSlices();}};
 $('junction-audit').onclick=()=>{try{const input={...guideInput(),nodeId:Number($('junction-select').value)},bound=guided;guided.junction=null;launch('junction',input,[input.mask.buffer],r=>{if(guided!==bound)return;guided.junction=r;guideText('junction-status','Degree '+r.node.degree+' · '+r.incident.length+' incidences\n'+r.angles.map(a=>'Incidences '+(a.incidence_a+1)+' / '+(a.incidence_b+1)+': '+(a.angle_deg===null?'unresolved':a.angle_deg.toFixed(1)+'°')).join('\n')+'\nShort branches '+r.findings.short_incident_branches+' · acute pairs '+r.findings.acute_pairs_below_25deg+' · nearby junctions '+r.nearby_junctions.length+'\nScreening only · simulation WITHHELD.');sync();},m=>guideText('junction-status',m));guideText('junction-status','Auditing native junction…');}catch(e){guideText('junction-status',e.message);}};
 $('junction-export').onclick=()=>{if(guided.junction&&guided.graph===currentGraph())download([JSON.stringify(guided.junction,null,2)+'\n'],'PulmoSIMU_junction_'+guided.junction.receipt_sha256.slice(0,12)+'.json','application/json');};
 function graphSync(pending){const g=currentGraph(),changed=graphBound!==seg||graphView!==g;const l=landmarks(),on=tubular()&&!pending;if(changed){graphBound=seg;graphView=g;const list=$('graph-branch');list.replaceChildren();if(g){$('graph-method').value=g.result.report.schema.endsWith('/2')?'topology':'tree';for(const e of g.result.edges){const o=document.createElement('option');o.value=String(e.id);o.textContent='Branch '+(e.id+1)+' · '+e.length_mm.toFixed(1)+' mm'+(e.from===e.to?' · closed loop':'');list.append(o);}graphStatus(graphSummary(g.result));}else graphStatus(tubular()?'No current graph. Select root and regenerate after mask edits.':'Select an airway, artery or vein label.');drawGraph();}
  $('graph-seeds').textContent='Root: '+(l.root?l.root.join(', '):'not set')+' · terminal landmarks '+l.terminals.length+(l.terminals.length?' · '+l.terminals.map(p=>p.join(',')).join(' / '):'');
  $('graph-root').disabled=!on;$('graph-terminal').disabled=!on||!l.root||l.terminals.length>=16;$('graph-clear-seeds').disabled=!on||(!l.root&&!l.terminals.length);$('graph-method').disabled=!on;$('graph-budget').disabled=!on||$('graph-method').value==='topology';$('graph-build').disabled=!on||!l.root;$('graph-clear').disabled=!g||pending;
  for(const id of ['graph-branch','graph-position','graph-jump','graph-overlay','graph-orbit'])$(id).disabled=!g||!g.result.edges.length||pending;
  $('graph-export').disabled=!g||pending||!g.result.report.graph_integrity_pass||g.result.report.topology_candidate_pass===false;$('graph-report-export').disabled=!g||pending;$('case-receipt-build').disabled=!seg||pending;$('case-receipt-export').disabled=!caseReceipt||pending;syncGraphStage();guideSync(pending);
 }
 $('graph-root').onclick=()=>{if(!tubular()||!seg.at(state.cross)){graphStatus('Root must be on an occupied voxel of the active label.');return;}const l=landmarks();l.root=state.cross.slice();l.terminals=l.terminals.filter(p=>p.join(',')!==l.root.join(','));invalidateGraph();};
 $('graph-terminal').onclick=()=>{if(!tubular()||!seg.at(state.cross)){graphStatus('Terminal must be inside the active label.');return;}const l=landmarks(),p=state.cross.slice(),key=p.join(',');if(!l.root||key===l.root.join(',')||l.terminals.some(v=>v.join(',')===key)||l.terminals.length>=16){graphStatus('Select a new terminal distinct from root and existing landmarks.');return;}l.terminals.push(p);invalidateGraph();};
 $('graph-clear-seeds').onclick=()=>{landmarkBook.delete(seg);invalidateGraph();};$('graph-budget').onchange=invalidateGraph;$('graph-method').onchange=invalidateGraph;
 $('graph-clear').onclick=()=>{graphBook.delete(seg);invalidateCase();sync();repaint();};
 $('graph-branch').onchange=()=>{guideSync(false);drawGraph();repaint();};$('graph-position').oninput=drawGraph;$('graph-orbit').oninput=drawGraph;$('graph-overlay').onchange=repaint;
 $('graph-jump').onclick=()=>{const e=graphBranch();if(!e)return;const i=Math.round((e.voxel_path.length-1)*Number($('graph-position').value)/100);state.cross=e.voxel_path[i].slice();renderSlices();};
 $('graph-build').onclick=()=>{if(!tubular()||stroke||vertices.length||firstContour||job||revBusy)return;try{const mask=seg.packedMask(),affine=currentStudy().spatial.voxel_to_ras_mm,l=landmarks();if(!l.root)throw Error('Set root first');graphBook.delete(seg);invalidateCase();launch($('graph-method').value==='topology'?'topology':'graph',{dims:seg.dims,mask,affine,structure:seg.structure,ctSha:seg.ctSha,baseSha:seg.digest,rootVoxel:l.root.slice(),terminalVoxels:l.terminals.map(p=>p.slice()),maxPaths:Number($('graph-budget').value)},[mask.buffer],result=>{graphBook.set(seg,{result,version:seg.version(),volume:state.volume});sync();repaint();advancedStatus().textContent='Candidate graph generated. Review in the centerline panel; simulation admission remains withheld.';},message=>graphStatus(message));graphStatus('Generating candidate graph locally…');}catch(e){graphStatus(e.message);}};
 $('graph-export').onclick=()=>{const g=currentGraph();if(!g?.result.report.graph_integrity_pass||g.result.report.topology_candidate_pass===false)return;const exact=revRows.find(r=>r.packed_mask_sha256===g.result.report.packed_mask_sha256);const envelope={candidate:g.result,exact_saved_revision_id:exact?.id||null,session_revision:seg.version(),simulation_admission:'WITHHELD'};download([JSON.stringify(envelope)+'\n'],'PulmoSIMU_'+seg.structure+'_candidate_'+g.result.graph_sha256.slice(0,12)+'.json','application/json');};
 $('graph-report-export').onclick=()=>{const g=currentGraph();if(g)download([JSON.stringify({report:g.result.report,graph_sha256:g.result.graph_sha256},null,2)+'\n'],'PulmoSIMU_graph_audit_'+g.result.graph_sha256.slice(0,12)+'.json','application/json');};
 const repairBook=new WeakMap();let repairBound=null,repairAppliedVersion=null;
 const repairStatus=msg=>{$('repair-status').textContent=msg;};
 function repairAnchors(){if(!seg)return {};let a=repairBook.get(seg);if(!a){a={};repairBook.set(seg,a);}return a;}
 function repairSync(pending,locked){
  const a=repairAnchors(),on=tubular()&&!pending&&!locked,proposal=!!stroke?.repairReport;
  if(repairBound===seg&&repairAppliedVersion!==null&&seg?.version()!==repairAppliedVersion){repairAppliedVersion=null;repairStatus('Previous repair status is historical: label revision changed. Re-evaluate the current mask.');}if(repairBound!==seg){repairAppliedVersion=null;repairBound=seg;repairStatus('Select anchors in two different connected components.');}
  $('repair-anchors').textContent='A: '+(a.a?.join(', ')||'not set')+' · B: '+(a.b?.join(', ')||'not set');
  for(const id of ['repair-a','repair-b'])$(id).disabled=!on;
  $('repair-clear').disabled=!on||(!a.a&&!a.b);
  for(const id of ['repair-min','repair-max','repair-limit'])$(id).disabled=!on;
  $('repair-preview').disabled=!on||!a.a||!a.b||!seg.at(a.a)||!seg.at(a.b)||a.a.join(',')===a.b.join(',');
  $('repair-apply').disabled=!proposal||locked||!!job||revBusy;$('repair-cancel').disabled=!proposal;$('repair-export').disabled=!proposal;
 }
 for(const k of ['a','b'])$('repair-'+k).onclick=()=>{if(!tubular()||!seg.at(state.cross)){repairStatus('Anchor must be inside the active label.');return;}repairAnchors()[k]=state.cross.slice();repairStatus('Anchor '+k.toUpperCase()+' captured.');sync();};
 $('repair-clear').onclick=()=>{repairBook.delete(seg);repairStatus('Anchors cleared.');sync();};
 $('repair-preview').onclick=()=>{if(!tubular()||stroke||vertices.length||firstContour||job||revBusy||seg.isLocked())return;try{
  const {a,b}=repairAnchors(),maxLength=$('repair-limit').valueAsNumber,minHU=$('repair-min').valueAsNumber,maxHU=$('repair-max').valueAsNumber,affine=currentStudy().spatial.voxel_to_ras_mm;
  const roi=PulmoSegTopology.repairROI(seg.dims,affine,a,b,maxLength),mask=seg.packedMask(),hu=new Float32Array(roi.shape.reduce((x,y)=>x*y,1));let k=0;
  for(let z=roi.lo[2];z<=roi.hi[2];z++)for(let y=roi.lo[1];y<=roi.hi[1];y++)for(let x=roi.lo[0];x<=roi.hi[0];x++)hu[k++]=state.volume.voxel(x,y,z);
  launch('repair',{dims:seg.dims,mask,affine,structure:seg.structure,ctSha:seg.ctSha,baseSha:seg.digest,a:a.slice(),b:b.slice(),maxLength,minHU,maxHU,hu},[mask.buffer,hu.buffer],result=>{
   const [w,h]=seg.dims;propose(Array.from(result.indices,i=>[[i%w,Math.floor(i/w)%h,Math.floor(i/(w*h))],0,1]));if(!stroke)throw Error('No gap proposal');stroke.repairReport=result.report;stroke.repairIndices=Array.from(result.indices);sync();
   const r=result.report;repairStatus('PREVIEW · '+r.added_voxels+' added voxels · '+r.path_length_mm.toFixed(2)+' mm\nComponents '+r.before.components_6+' → '+r.after.components_6+' · Euler '+r.before.euler+' → '+r.after.euler+' · cavities '+r.before.cavities+' → '+r.after.cavities+'\nAdded HU '+r.added_hu_min+' to '+r.added_hu_max+' · verify CT overlay before Apply. No anatomical validation.');advancedStatus().textContent='Gap preview ready; mask unchanged.';
  },repairStatus);repairStatus('Searching bounded HU-constrained path…');
 }catch(e){repairStatus(e.message);}};
 $('repair-apply').onclick=()=>{if(stroke?.repairReport)$('draft-apply').onclick();};$('repair-cancel').onclick=()=>{if(stroke?.repairReport)cancel();};
 $('repair-export').onclick=()=>{if(stroke?.repairReport)download([JSON.stringify({report:stroke.repairReport,added_indices:stroke.repairIndices},null,2)+'\n'],'PulmoSIMU_gap_proposal_'+stroke.repairReport.proposal_sha256.slice(0,12)+'.json','application/json');};
 const networkColors={airway_lumen:'#e1c582',pulmonary_artery:'#e67d73',pulmonary_vein:'#86b4da'};
 let netResult=null,netKey='',netSurface=null,netVolume=null,netDrawKey='',bundlePlan=null,bundleVolume=null;
 const networkStatus=msg=>{$('network-report').textContent=msg;},bundleStatus=msg=>{$('bundle-report').textContent=msg;};
 const tubularLabels=()=>segLabels.list().filter(l=>PulmoSegGraph.kinds.includes(l.structure));
 const netGraphs=()=>tubularLabels().flatMap(l=>{const g=currentGraph(l)?.result;return g?[{structure:l.structure,g}]:[];});
 const networkStamp=()=>tubularLabels().map(l=>l.structure+':'+l.digest+':'+l.version()+':'+(currentGraph(l)?.result.graph_sha256||'none')).join('|')+'|'+$('network-radius').value;
 function drawNetwork(){
  const cv=$('network-canvas'),ctx=cv.getContext('2d'),graphs=netGraphs(),angle=Number($('network-orbit').value)*Math.PI/180,project=p=>[p[0]*Math.cos(angle)+p[1]*Math.sin(angle),-p[2]];let lo=[Infinity,Infinity],hi=[-Infinity,-Infinity];ctx.clearRect(0,0,cv.width,cv.height);ctx.fillStyle='#c2ccd1';ctx.font='12px system-ui';
  if(!graphs.length){ctx.fillText('Generate graphs for tubular labels first',12,22);return;}
  for(const {g} of graphs)for(const e of g.edges)for(const p of e.ras_path_mm){const v=project(p);lo=lo.map((x,j)=>Math.min(x,v[j]));hi=hi.map((x,j)=>Math.max(x,v[j]));}
  if(!Number.isFinite(lo[0])){ctx.fillText('No candidate branches to display',12,22);return;}
  const scale=Math.min((cv.width-46)/Math.max(1,hi[0]-lo[0]),(cv.height-46)/Math.max(1,hi[1]-lo[1])),map=p=>{const v=project(p);return [cv.width/2+(v[0]-(lo[0]+hi[0])/2)*scale,cv.height/2+(v[1]-(lo[1]+hi[1])/2)*scale];};
  for(const {structure,g} of graphs){ctx.strokeStyle=networkColors[structure];ctx.lineWidth=structure==='airway_lumen'?4:2;ctx.setLineDash(structure==='pulmonary_artery'?[6,3]:structure==='pulmonary_vein'?[2,3]:[]);for(const e of g.edges){ctx.beginPath();e.ras_path_mm.forEach((p,i)=>{const [x,y]=map(p);if(i)ctx.lineTo(x,y);else ctx.moveTo(x,y);});ctx.stroke();}for(const n of g.nodes){const [x,y]=map(n.ras_mm);ctx.fillStyle=networkColors[structure];ctx.beginPath();ctx.arc(x,y,n.role==='user-root'?4:2,0,2*Math.PI);ctx.fill();}}
  ctx.setLineDash([]);ctx.fillStyle='#c2ccd1';ctx.fillText('Native RAS · '+graphs.length+' candidate networks',12,16);
  const issue=netResult?.findings[Number($('network-finding').value)];if(issue?.voxel){const a=netResult.voxel_to_ras_mm,v=issue.voxel,pt=a.slice(0,3).map(r=>r[0]*v[0]+r[1]*v[1]+r[2]*v[2]+r[3]),[x,y]=map(pt);ctx.strokeStyle='#fff';ctx.lineWidth=2;ctx.beginPath();ctx.arc(x,y,7,0,2*Math.PI);ctx.stroke();}
 }
 function drawNetworkSlice(plane,ctx,h){const [a,b]=axes[plane],c=3-a-b;for(const {structure,g} of netGraphs()){ctx.fillStyle=networkColors[structure];for(const e of g.edges)for(const p of e.voxel_path)if(p[c]===state.cross[c]){const y=plane==='axial'?p[b]:(1-p[b]/(state.volume.dims[2]-1))*(h-1);ctx.fillRect(p[a]-.7,y-.7,1.4,1.4);}}}
 function clearNetwork(msg){netResult=null;netKey='';netDrawKey='';netSurface=null;netVolume=null;$('network-finding').replaceChildren();networkStatus(msg);}
 function networkText(r){return (r.all_three_labels_present?'All three tubular labels loaded':'Partial review · '+r.entries.length+'/3 tubular labels')+' · simulation WITHHELD\n'+r.entries.map(e=>{const g=e.graph_alignment,m=e.surface;return e.structure+' · '+e.mask_voxels+' mask voxels\n'+(g?g.unique_voxel_points+' graph points · '+g.ras_mismatches+' RAS mismatches · '+g.outside_mask_references+' outside-mask references':'No current graph')+'\n'+(m?.samples!==undefined?m.inside+'/'+m.samples+' samples inside surface · '+m.outside+' outside · '+m.boundary+' boundary · '+m.ambiguous+' ambiguous · '+(m.sample_alignment_pass?'PASS':'FLAG')+'\n'+m.surface_source+' (stride '+m.stride+')':m?.error||'Surface audit not available');}).join('\n\n')+'\n\n'+r.pairs.map(p=>p.a+' / '+p.b+'\n'+p.mask_overlap_voxels+' shared mask voxels · '+(p.coincident_graph_voxels??'not compared')+' coincident graph points\n'+(p.nearest_centerline_voxel_pair?p.nearest_centerline_voxel_pair.distance_mm.toFixed(2)+' mm nearest centerline voxels':p.near_search_complete===true?'No centerline pair within radius':'Proximity not fully compared')).join('\n')+'\n\n'+r.findings.length+' review findings · '+(r.cross_label_mask_overlap_voxels_sum?'mask overlap requires review':'no shared mask voxels among reviewed pairs')+'. No anatomical or clinical validation.';}
 function networkSync(pending){
  const key=networkStamp();if(netResult&&(netKey!==key||netSurface!==surfaceData||netVolume!==state.volume))clearNetwork('Case, graph, surface or radius changed. Audit again.');
  if(netDrawKey!==key){netDrawKey=key;drawNetwork();}
  $('network-audit').disabled=!tubularLabels().length||pending;$('network-radius').disabled=pending||!tubularLabels().length;$('network-overlay').disabled=!netGraphs().length;$('network-orbit').disabled=!netGraphs().length;
  $('network-export').disabled=!netResult||pending;$('network-finding').disabled=!netResult||pending||!$('network-finding').options.length;$('network-jump').disabled=$('network-finding').disabled;
 }
 $('network-orbit').oninput=drawNetwork;$('network-overlay').onchange=repaint;$('network-finding').onchange=drawNetwork;
 $('network-radius').onchange=()=>{clearNetwork('Review radius changed. Audit again.');sync();};
 $('network-jump').onclick=()=>{const f=netResult?.findings[Number($('network-finding').value)];if(f?.voxel){state.cross=f.voxel.slice();renderSlices();}};
 $('network-audit').onclick=()=>{if(!seg||stroke||vertices.length||firstContour||job||revBusy||bundlePlan)return;try{checkSurface();clearNetwork('Auditing graph / mask / surface alignment locally…');const labels=tubularLabels().map(l=>{const graph=currentGraph(l)?.result||null,mesh=surfaceData?.seg===l?{vertices:surfaceData.result.vertices.slice(),triangles:surfaceData.result.triangles.slice(),report:surfaceData.result.report}:null;return {structure:l.structure,baseSha:l.digest,mask:l.packedMask(),graph,mesh};});const key=networkStamp(),sv=surfaceData,volume=state.volume,transfers=labels.flatMap(l=>l.mesh?[l.mask.buffer,l.mesh.vertices.buffer,l.mesh.triangles.buffer]:[l.mask.buffer]);
  launch('network',{ctSha:seg.ctSha,dims:seg.dims,affine:currentStudy().spatial.voxel_to_ras_mm,labels,radius:$('network-radius').valueAsNumber},transfers,result=>{if(key!==networkStamp()||sv!==surfaceData||volume!==state.volume){clearNetwork('Review inputs changed; audit discarded.');sync();return;}netResult=result;netKey=key;netSurface=sv;netVolume=volume;const list=$('network-finding');list.replaceChildren();result.findings.forEach((f,i)=>{if(!f.voxel)return;const o=document.createElement('option');o.value=String(i);o.textContent=f.message;list.append(o);});networkStatus(networkText(result));drawNetwork();sync();repaint();},networkStatus);
 }catch(e){networkStatus(e.message);}};
 $('network-export').onclick=()=>{if(netResult&&netKey===networkStamp()&&netSurface===surfaceData&&netVolume===state.volume)download([JSON.stringify(netResult,null,2)+'\n'],'PulmoSIMU_network_review_'+netResult.audit_sha256.slice(0,12)+'.json','application/json');};
 function bundleSync(pending){if(bundlePlan&&(bundleVolume!==state.volume||bundlePlan.snapshot.some(([l,v,k])=>segLabels.get(l.structure)!==l||l.version()!==v||l.isLocked()!==k)||bundlePlan.snapshot.length!==segLabels.list().length)){bundlePlan=null;bundleStatus('Case changed; restore preview invalidated.');}const on=!!seg&&!pending;$('bundle-name').disabled=!on;$('bundle-export').disabled=!on;$('bundle-import').disabled=!on;$('bundle-apply').disabled=!bundlePlan||!!job||revBusy||!bundlePlan.total_changed;$('bundle-cancel').disabled=!bundlePlan;}
 function bundleReady(){return !!seg&&!stroke&&!vertices.length&&!firstContour&&!job&&!revBusy&&!bundlePlan;}
 function bundleGuard(labels,volume,versions){if(state.volume!==volume||labels.length!==segLabels.list().length||labels.some((l,i)=>segLabels.get(l.structure)!==l||l.version()!==versions[i]||l.isLocked()!==versions[i+labels.length]))throw Error('Case changed; operation canceled');}
 $('bundle-export').onclick=async()=>{if(!bundleReady())return;const labels=segLabels.list(),v=state.volume,versions=[...labels.map(l=>l.version()),...labels.map(l=>l.isLocked())];try{revBusy=true;sync();bundleStatus('Capturing every loaded label revision…');const result=await PulmoSegCase.capture(labels,currentStudy().spatial.voxel_to_ras_mm,$('bundle-name').value);bundleGuard(labels,v,versions);download([JSON.stringify(result)+'\n'],'PulmoSIMU_case_bundle_'+result.bundle_sha256.slice(0,16)+'.json','application/json');bundleStatus('Exported '+result.labels.length+' verified label snapshots · '+result.bundle_sha256.slice(0,16)+'. Exact CT and base masks still required.');}catch(e){bundleStatus(e.message);}finally{revBusy=false;sync();}};
 $('bundle-import').onchange=async e=>{const file=e.target.files?.[0];e.target.value='';if(!file||!bundleReady())return;const labels=segLabels.list(),v=state.volume,versions=[...labels.map(l=>l.version()),...labels.map(l=>l.isLocked())];try{revBusy=true;sync();bundleStatus('Verifying case bundle and all target masks…');if(file.size>PulmoSegCase.MAX_BUNDLE+1)throw Error('Case bundle exceeds 96 MiB');const result=await PulmoSegCase.preview(JSON.parse(await file.text()),labels,currentStudy().spatial.voxel_to_ras_mm);bundleGuard(labels,v,versions);bundlePlan=result;bundleVolume=v;bundleStatus('RESTORE PREVIEW · '+result.name+' · '+result.total_changed+' changed voxels across '+result.rows.length+' labels\n'+result.rows.map(r=>r.label.structure+' · '+r.metrics.current_voxels+' → '+r.metrics.saved_voxels+' voxels · '+r.plan.size+' changes').join('\n')+'\nNo mask changed. Restore all labels or Cancel. Derived graphs/surfaces will be rebuilt.');}catch(e){bundleStatus('Restore rejected: '+e.message);}finally{revBusy=false;sync();}};
 $('bundle-cancel').onclick=()=>{bundlePlan=null;bundleStatus('Case restore canceled. All masks unchanged.');sync();};
 $('bundle-apply').onclick=()=>{if(!bundlePlan||bundleVolume!==state.volume||revBusy||job)return;const plan=bundlePlan;try{const restored=PulmoSegCase.apply(plan,segLabels.list(),currentStudy().spatial.voxel_to_ras_mm);bundlePlan=null;for(const r of restored){const l=r.label,item={delta:r.plan.delta};if(l===seg){undo.push(item);redo=[];while(undo.length>24||undo.length>1&&undo.reduce((sum,x)=>sum+(x.delta?.byteLength||x.length*96),0)>32*1024*1024)undo.shift();}else{const h=history.get(l)||{undo:[],redo:[]};h.undo.push(item);h.redo=[];while(h.undo.length>24||h.undo.length>1&&h.undo.reduce((sum,x)=>sum+(x.delta?.byteLength||x.length*96),0)>32*1024*1024)h.undo.shift();history.set(l,h);}revParent.set(l,r.revisionId);graphBook.delete(l);}clearSurface();invalidateCase();clearNetwork('Case restored. Rebuild derived graphs and audit again.');updateSegUI('Case revision restored · all changed labels unreviewed');renderSlices();bundleStatus('Restored '+restored.length+' changed labels · '+plan.total_changed+' voxels. Unchanged labels retained; per-label Undo available. Rebuild derived candidates.');}catch(e){bundlePlan=null;bundleStatus(e.message);updateSegUI('Case restore stopped; review current masks');}sync();};
 $('case-receipt-build').onclick=()=>{if(!seg||stroke||vertices.length||firstContour||job||revBusy)return;try{caseReceipt=null;const labels=segLabels.list().map(s=>{const g=currentGraph(s)?.result;return {structure:s.structure,baseSha:s.digest,version:s.version(),mask:s.packedMask(),graph:g?{graph_sha256:g.graph_sha256,packed_mask_sha256:g.report.packed_mask_sha256,source_ct_sha256:g.report.source_ct_sha256,base_mask_sha256:g.report.base_mask_sha256,structure:g.report.structure,graph_integrity_pass:g.report.graph_integrity_pass,topology_candidate_pass:g.report.topology_candidate_pass??null}:null};});launch('caseReceipt',{ctSha:seg.ctSha,dims:seg.dims,affine:currentStudy().spatial.voxel_to_ras_mm,labels},labels.map(l=>l.mask.buffer),result=>{caseReceipt=result;caseStatus('Case revision '+result.case_revision_sha256.slice(0,16)+' · '+result.entries.length+' loaded labels\n'+result.entries.map(e=>e.structure+' · '+e.packed_mask_sha256.slice(0,12)+' · '+(e.graph_candidate?'candidate graph linked':'no current graph')).join('\n')+'\nSimulation WITHHELD. This receipt is not a storage backup.');sync();},message=>caseStatus(message));caseStatus('Hashing loaded label masks locally…');}catch(e){caseStatus(e.message);}};
 $('case-receipt-export').onclick=()=>{if(!caseReceipt)return;download([JSON.stringify(caseReceipt,null,2)+'\n'],'PulmoSIMU_case_revision_'+caseReceipt.case_revision_sha256.slice(0,12)+'.json','application/json');};
 let tilePlan=null,tilePage=null,tileBound=null,tileCoverage=null,tileReports=new Map(),tileBusy=false,tileCoverageToken=0;
 const tileText=(id,text)=>$(id).textContent=text;
 function tileClear(message='Prepare the active label inventory first.'){tileCoverageToken++;tilePlan=null;tilePage=null;tileBound=null;tileCoverage=null;tileReports.clear();tileText('tile-status',message);tileText('tile-detail','');tileText('tile-coverage','');tileText('tile-verify-status','');$('tile-number').value='1';PulmoNativeView.draw($('tile-canvas'),[]);}
 function tileCurrent(){return tileBound&&tileBound.label===seg&&tileBound.version===seg?.version()&&tileBound.volume===state.volume;}
 function tileInput(){return {ctSha:seg.ctSha,baseSha:seg.digest,version:seg.version(),structure:seg.structure,dims:seg.dims,affine:currentStudy().spatial.voxel_to_ras_mm,mask:seg.packedMask()};}
 function tileSync(pending){if(tilePlan&&!tileCurrent())tileClear('Active label or source revision changed. Prepare a new inventory.');const ready=!!seg&&!pending&&!tileBusy,has=!!tilePlan&&ready,n=Number($('tile-number').value);$('tile-plan').disabled=!ready;$('tile-number').disabled=!has;$('tile-contacts').disabled=!has;$('tile-page').disabled=!has||!Number.isInteger(n)||n<1||n>tilePlan.active_tile_ids.length;$('tile-prev').disabled=!has||n<=1;$('tile-next').disabled=!has||n>=tilePlan.active_tile_ids.length;$('tile-batch').disabled=!has||tilePlan.active_tile_ids.length>64;$('tile-export-page').disabled=!ready||!tilePage;$('tile-export-index').disabled=!ready||!tileCoverage;$('tile-prepare-verify').disabled=!ready||!tileCoverage;$('tile-verify').disabled=!!pending||tileBusy;$('tile-verify-text').disabled=!!pending||tileBusy;$('tile-export-plan').disabled=!has;$('tile-export-mask').disabled=!has;}
 function tileUpdateCoverage(c){tileCoverage=c;tileText('tile-coverage',c.reviewed_tiles+' / '+c.total_active_tiles+' active tiles reviewed · '+c.status+'\n'+c.triangles.toLocaleString()+' triangles · '+(c.unbalanced_seam_edges===null?'seam closure not established':c.unbalanced_seam_edges+' unbalanced seam edges')+'\n'+c.contact_status+' · '+c.contact_findings+' candidate contact findings. Fixed same-label scope only.');}
 async function tileRefreshCoverage(p){const token=++tileCoverageToken,rows=[...tileReports.values()];tileCoverage=null;const a=PulmoNativeTiled.accumulator(p);for(const r of rows)await a.add(r);const c=await a.finish();if(token===tileCoverageToken&&tilePlan===p&&tileCurrent())tileUpdateCoverage(c);}
 $('tile-plan').onclick=()=>{if(!bundleReady()||tileBusy)return;try{tileClear();const input=tileInput(),label=seg,volume=state.volume,version=seg.version();tileText('tile-status','Scanning packed native mask inventory locally…');launch('tilePlan',input,[input.mask.buffer],p=>{tilePlan=p;tileBound={label,volume,version};$('tile-number').max=p.active_tile_ids.length;tileText('tile-status',p.structure+' · '+p.occupied_voxels.toLocaleString()+' occupied voxels\n'+p.active_tile_ids.length.toLocaleString()+' active tiles · '+p.skipped_provably_empty_tiles.toLocaleString()+' provably empty tiles skipped\n'+p.source_dimensions.join(' × ')+' native voxels · plan '+p.plan_sha256.slice(0,12));sync();},m=>{tileClear(m);sync();});}catch(e){tileClear(e.message);sync();}};
 $('tile-number').oninput=sync;
 function tileRun(n){if(!bundleReady()||!tileCurrent()||!tilePlan||tileBusy)return;const p=tilePlan,index=n-1;if(!Number.isInteger(index)||index<0||index>=p.active_tile_ids.length)return;try{tilePage=null;$('tile-number').value=n;tileText('tile-detail','Extracting and checking native tile '+n+'…');const input=tileInput(),contacts=$('tile-contacts').checked;launch('tilePage',{input,plan:p,index,contacts},[input.mask.buffer],result=>{if(tilePlan!==p||!tileCurrent())return;tilePage=result;const r=result.report;if(!result.triangles.length){PulmoNativeView.draw($('tile-canvas'),[]);}else PulmoNativeView.draw($('tile-canvas'),[{structure:p.structure,vertices:result.vertices,triangles:result.triangles,paths:[]}],{yaw:.45,pitch:.25,opacity:.8,graphs:false});const previous=tileReports.get(index);if(tileReports.size<256||previous){if(!previous||r.contact.status!=='NOT_REQUESTED'||previous.contact.status==='NOT_REQUESTED')tileReports.set(index,r);}tileText('tile-detail','Tile '+n+' / '+p.active_tile_ids.length+' · native origin '+r.owned_cube_lower_inclusive.join(', ')+'\n'+r.triangles.toLocaleString()+' triangles · '+r.mixed_cubes+' mixed / '+r.owned_cubes+' owned cubes\n'+r.status+' · '+r.open_seam_edges+' open seam edges\n'+r.contact.status+(r.contact.comparison_count?' · '+r.contact.comparison_count+' owned comparisons':'')+(tileReports.size>=256?'\n256-receipt local index cap; use offline runner for full coverage.':''));void tileRefreshCoverage(p).then(sync).catch(e=>tileText('tile-coverage',e.message));sync();},m=>{tileText('tile-detail','Tile withheld: '+m);sync();});}catch(e){tileText('tile-detail',e.message);sync();}}
 $('tile-page').onclick=()=>tileRun(Number($('tile-number').value));$('tile-prev').onclick=()=>tileRun(Number($('tile-number').value)-1);$('tile-next').onclick=()=>tileRun(Number($('tile-number').value)+1);
 $('tile-batch').onclick=()=>{if(!bundleReady()||!tileCurrent()||tileBusy||tilePlan.active_tile_ids.length>64)return;const p=tilePlan,input=tileInput(),contacts=$('tile-contacts').checked;tileText('tile-coverage','Auditing all active tiles locally…');try{launch('tileBatch',{input,plan:p,contacts},[input.mask.buffer],result=>{if(tilePlan!==p||!tileCurrent())return;tileCoverageToken++;tileReports.clear();for(const r of result.receipts)tileReports.set(r.tile_index,r);tileUpdateCoverage(result.coverage);tileText('tile-detail','Batch complete. Select an individual tile to inspect or export its geometry.');sync();},m=>{tileText('tile-coverage','Batch withheld: '+m+' · use offline runner for larger or more complex cases.');sync();});}catch(e){tileText('tile-coverage',e.message);sync();}};
 $('tile-export-page').onclick=()=>{if(!tilePage||!tileCurrent())return;const r=tilePage.report,body={report:r,vertices_ras_mm:Array.from(tilePage.vertices),triangles:Array.from(tilePage.triangles),global_lattice_edge_keys:tilePage.keys};download([JSON.stringify(body)+'\n'],'PulmoSIMU_native_tile_'+r.tile_id+'_'+r.tile_sha256.slice(0,12)+'.json','application/json');};
 const tileBundle=()=>({schema:'pulmosimu.native-tile-coverage-bundle/1',plan:tilePlan,coverage:tileCoverage,receipts:[...tileReports.values()]});
 $('tile-export-index').onclick=()=>{if(tileCoverage&&tileCurrent())download([JSON.stringify(tileBundle())+'\n'],'PulmoSIMU_native_coverage_'+tileCoverage.coverage_sha256.slice(0,12)+'.json','application/json');};
 $('tile-prepare-verify').onclick=()=>{if(tileCoverage&&tileCurrent()){$('tile-verify-text').value=JSON.stringify(tileBundle());tileText('tile-verify-status','Current coverage bundle prepared. Verify separately.');}};
 $('tile-verify').onclick=async()=>{if(tileBusy||job)return;tileBusy=true;sync();try{const input=$('tile-verify-text').value;if(input.length>64*1024*1024)throw Error('Interactive coverage bundle exceeds 64 MiB');const r=await PulmoNativeTiled.verifyCoverageBundle(JSON.parse(input));tileText('tile-verify-status','Integrity VERIFIED · '+(tileCoverage?(tileCoverage.coverage_sha256===r.coverage_sha256?'matches current coverage':'different from current coverage'):'no current coverage to compare')+' · '+r.coverage_sha256.slice(0,16)+' · hashes are not signatures.');}catch(e){tileText('tile-verify-status','Rejected: '+e.message);}finally{tileBusy=false;sync();}};

 $('tile-export-plan').onclick=()=>{if(tilePlan&&tileCurrent())download([JSON.stringify(tilePlan,null,2)+'\n'],'PulmoSIMU_tile_plan_'+tilePlan.plan_sha256.slice(0,12)+'.json','application/json');};
 $('tile-export-mask').onclick=async()=>{if(!tilePlan||!tileCurrent()||tileBusy)return;const p=tilePlan,input=tileInput();tileBusy=true;sync();try{await PulmoNativeTiled.verifyPlan(p,input);if(tilePlan===p&&tileCurrent())download([input.mask],'PulmoSIMU_packed_mask_'+p.plan_sha256.slice(0,12)+'.bin','application/octet-stream');}catch(e){tileText('tile-status',e.message);}finally{tileBusy=false;sync();}};
  let hydraulicPages=new Map(),hydraulicCoverage=null,sectionDialog=null,sectionBusy=false;
 let nativeTwin=null,meshContact=null,hydraulicAudit=null,contactHighlight=null,twinStamp='',twinVolume=null,twinEpoch=null,twinTimer=0,twinDirection=1;
 const twinKey=()=>JSON.stringify(segLabels.list().map(l=>[l.structure,l.digest,l.version(),currentGraph(l)?.result.graph_sha256||null]).sort((a,b)=>a[0].localeCompare(b[0])));
 const twinStatus=s=>$('twin-status').textContent=s;
 let qa57Result=null,qa57Stamp='',qa57Volume=null;
 const qa57Key=()=>JSON.stringify([twinKey(),$('qa57-mode').value,$('qa57-mode').value==='sampled'?nativeTwin?.report.preview_sha256??null:null,$('qa57-mode').value==='sampled'?motionEpoch:null]);
 function qa57Clear(message='Ready for current native labels.'){qa57Result=null;qa57Stamp='';qa57Volume=null;$('qa57-report').textContent=message;$('qa57-integrity').textContent='';}
 function qa57Sync(pending){if(qa57Result&&(qa57Stamp!==qa57Key()||qa57Volume!==state.volume))qa57Clear('Source, label, graph or preview changed. Re-audit.');const ready=!!seg&&!pending&&!targetBusy&&($('qa57-mode').value==='static'||!!nativeTwin?.objects.length&&nativeTwin.report.reconstruction_stride===1);$('qa57-mode').disabled=!!pending;$('qa57-run').disabled=$('qa57-verify').disabled=!ready;$('qa57-export').disabled=$('qa57-prepare').disabled=!ready||!qa57Result;}
 function qa57Inputs(){const study=currentStudy(),labels=segLabels.list().map(l=>({structure:l.structure,baseSha:l.digest,version:l.version(),mask:l.packedMask(),graph:currentGraph(l)?.result||null})),input={ctSha:seg.ctSha,dims:seg.dims,affine:study.spatial.voxel_to_ras_mm,labels},transfers=labels.map(l=>l.mask.buffer);if($('qa57-mode').value==='sampled'){if(!nativeTwin||nativeTwin.report.reconstruction_stride!==1)throw Error('Build a current native stride-1 preview first.');input.preview=nativeTwin.report;input.objects=nativeTwin.objects.map(o=>({structure:o.structure,vertices:o.vertices.slice(),triangles:o.triangles.slice(),...(o.delta?{delta:o.delta.slice()}: {})}));for(const o of input.objects)transfers.push(o.vertices.buffer,o.triangles.buffer,...(o.delta?[o.delta.buffer]:[]));}return {input,transfers};}
 function qa57Render(r){const lines=[r.status,'Physiology admission: WITHHELD','Active tiles: '+r.active_tiles+' · triangles: '+(r.triangles??'not evaluated'),...r.topology.map(t=>t.structure+' · '+t.status+' · invalid links: '+(t.invalid_interior_vertex_links??'—')+' interior / '+(t.invalid_seam_vertex_links??'—')+' seam'),r.static_contacts.status,...(r.static_contacts.rows??[]).map(t=>t.a+' / '+t.b+' · '+t.status+' · compared '+t.compared_tile_pairs+' + pruned '+t.pruned_disjoint_tile_pairs+' / '+t.expected_tile_pairs+' · '+(t.transverse_intersections+t.coplanar_area_overlaps+t.point_or_edge_contacts+t.ambiguous_numerical)+' candidate triangle pairs'),r.motion_reconciliation.status];if(r.motion_reconciliation.reason)lines.push(r.motion_reconciliation.reason);if(r.motion_reconciliation.completed_phases)lines.push('Sampled phases: '+r.motion_reconciliation.completed_phases.join(', ')+' · fixed counts match: '+r.motion_reconciliation.phase0_counts_match);lines.push('SHA-256: '+r.audit_sha256);$('qa57-report').textContent=lines.join('\n');}
 function qa57Run(verify=false){if(!bundleReady()||targetBusy)return;try{const {input,transfers}=qa57Inputs(),stamp=qa57Key(),volume=state.volume;let payload=input;if(verify){const text=$('qa57-paste').value;if(text.length>8*1024*1024)throw Error('Receipt too large');payload={receipt:JSON.parse(text),input};$('qa57-integrity').textContent='Recomputing exact current inputs…';}else qa57Clear('Auditing global vertex links and owned native pairs…');launch(verify?'integratedQAVerify':'integratedQA',payload,transfers,r=>{if(qa57Key()!==stamp||state.volume!==volume){qa57Clear('Result discarded: source or preview changed.');sync();return;}qa57Result=r;qa57Stamp=stamp;qa57Volume=volume;qa57Render(r);if(verify)$('qa57-integrity').textContent='Verified SHA-256 and exact canonical current-input replay (not a signature).';advancedStatus().textContent='Integrated native QA finished.';sync();},err=>{(verify?$('qa57-integrity'):$('qa57-report')).textContent='Withheld: '+err;sync();});}catch(e){(verify?$('qa57-integrity'):$('qa57-report')).textContent='Withheld: '+e.message;}}
 $('qa57-mode').onchange=()=>{qa57Clear();sync();};$('qa57-run').onclick=()=>qa57Run();$('qa57-verify').onclick=()=>qa57Run(true);
 $('qa57-export').onclick=()=>{if(qa57Result&&qa57Stamp===qa57Key())download([JSON.stringify(qa57Result,null,2)+'\n'],'PulmoSIMU_integrated_QA_'+qa57Result.audit_sha256.slice(0,12)+'.json','application/json');};
 $('qa57-prepare').onclick=()=>{if(qa57Result&&qa57Stamp===qa57Key()){$('qa57-paste').value=JSON.stringify(qa57Result);$('qa57-integrity').textContent='Current receipt prepared.';}};

 const twinTargets=new Map();let targetsEpoch=-1,targetBusy=false,targetRequest=0;
 function targetText(message=''){const lines=[...twinTargets.values()].map(t=>t.structure+' · '+t.classification+' · '+t.packed_mask_sha256.slice(0,12));$('twin-target-status').textContent=[message,...lines].filter(Boolean).join('\n')||'No expiration masks loaded.';}
 function resetTargets(){targetRequest++;targetBusy=false;twinTargets.clear();targetsEpoch=motionEpoch;targetText();}
 function targetChanged(){if(['nativeTwin','meshContact','hydraulic'].includes(job?.kind))cancelJob();clearTwin('Expiration reference changed. Build and audit again.');sync();}
 async function registerTarget(study,manifest,raw,classification){return PulmoNativeVerification.targetMask(study,manifest,raw,classification);}
 $('twin-target-files').onchange=async e=>{const files=[...e.target.files];e.target.value='';if(!motion||!movingStudy||job||!files.length)return;
 const token=++targetRequest,epoch=motionEpoch,study=movingStudy;targetBusy=true;sync();try{const json=files.filter(f=>f.name.toLowerCase().endsWith('.json')),raw=files.filter(f=>!f.name.toLowerCase().endsWith('.json'));if(json.length!==1||raw.length!==1||json[0].size>64*1024||raw[0].size>250000000)throw Error('Select exactly one mask manifest JSON and one raw binary file');const manifest=JSON.parse(await json[0].text()),t=await registerTarget(study,manifest,new Uint8Array(await raw[0].arrayBuffer()),'user_supplied');if(token!==targetRequest||epoch!==motionEpoch||study!==movingStudy)return;twinTargets.set(t.structure,t);targetsEpoch=epoch;targetText('Exact moving CT mask identity verified.');targetChanged();}catch(err){if(token===targetRequest)targetText('Import rejected: '+err.message);}finally{if(token===targetRequest){targetBusy=false;sync();}}};
 $('twin-target-clear').onclick=()=>{resetTargets();targetChanged();};
 $('twin-target-fixture').onclick=async()=>{if(!motion||!movingStudy||twinFixtureVolume!==state.volume||!movingVolume||job)return;const token=++targetRequest,epoch=motionEpoch,study=movingStudy,mv=movingVolume,d=study.source.dimensions;targetBusy=true;sync();try{const made=[];for(const structure of ['airway_lumen','pulmonary_vein']){if(!segLabels.get(structure))continue;const raw=new Uint8Array(d.reduce((a,b)=>a*b,1));for(let z=0;z<d[2];z++)for(let y=0;y<d[1];y++)for(let x=0;x<d[0];x++){const hu=mv.voxel(x,y,z);raw[x+d[0]*(y+d[1]*z)]=structure==='airway_lumen'?+(hu<=-800):+(hu===-600);}const manifest={schema:'pulmosimu.mask/1',ct_sha256:study.source.sha256,mask_sha256:await sha256(raw.buffer),structure,dimensions:d,voxel_to_ras_mm:study.spatial.voxel_to_ras_mm,encoding:'uint8-x-fast-binary'};made.push(await registerTarget(study,manifest,raw,'manufactured_hu_fixture_NOT_patient_annotation'));}if(token!==targetRequest||epoch!==motionEpoch)return;twinTargets.clear();for(const t of made)twinTargets.set(t.structure,t);targetsEpoch=epoch;targetText('Manufactured HU-derived reference only; not independent clinical ground truth.');targetChanged();}catch(err){if(token===targetRequest)targetText(err.message);}finally{if(token===targetRequest){targetBusy=false;sync();}}};
 const receiptStatus=s=>$('twin-receipt-status').textContent=s;
 async function checkReceipt(text){try{if(text.length>4*1024*1024)throw Error('Audit exceeds 4 MiB');const receipt=JSON.parse(text),r=receipt.schema==='pulmosimu.integrated-verification-evidence/1'?await PulmoMeshContact.verifyEvidence(receipt,nativeTwin?.report??null,meshContact,hydraulicAudit):receipt.schema==='pulmosimu.hydraulic-geometry-candidate/1'?await PulmoHydraulicGeometry.verifyReport(receipt,hydraulicAudit):receipt.schema==='pulmosimu.mesh-contact-audit/1'?await PulmoMeshContact.verifyReport(receipt,meshContact):await PulmoNativeVerification.verifyReport(receipt,nativeTwin?.report??null);receiptStatus('Integrity VERIFIED · '+(r.matches_current===true?'matches current audit':r.matches_current===false?'different from current audit':'no current audit to compare')+' · '+r.sha256.slice(0,16)+' · not a cryptographic signature.');}catch(err){receiptStatus('Rejected: '+err.message);}}
 $('twin-receipt-file').onchange=async e=>{const file=e.target.files?.[0];e.target.value='';if(!file)return;try{if(file.size>4*1024*1024)throw Error('Audit exceeds 4 MiB');await checkReceipt(await file.text());}catch(err){receiptStatus('Rejected: '+err.message);}};
 $('twin-receipt-verify').onclick=()=>checkReceipt($('twin-receipt-text').value);
 $('twin-evidence-text').onclick=async()=>{if(!nativeTwin)return;try{const current=nativeTwin,contact=meshContact,hydraulic=hydraulicAudit,report=await PulmoMeshContact.evidence(current.report,contact,hydraulic);if(current!==nativeTwin||contact!==meshContact||hydraulic!==hydraulicAudit)return;$('twin-receipt-text').value=JSON.stringify(report);receiptStatus('Current evidence prepared as JSON text. Copy or save it; verification is a separate action.');}catch(e){receiptStatus(e.message);}};
 $('twin-evidence-export').onclick=async()=>{if(!nativeTwin)return;try{const current=nativeTwin,contact=meshContact,hydraulic=hydraulicAudit,report=await PulmoMeshContact.evidence(current.report,contact,hydraulic);if(current!==nativeTwin||contact!==meshContact||hydraulic!==hydraulicAudit)return;download([JSON.stringify(report,null,2)+'\n'],'PulmoSIMU_integrated_evidence_'+report.evidence_sha256.slice(0,12)+'.json','application/json');receiptStatus('Exported integrated evidence '+report.evidence_sha256.slice(0,16)+'.');}catch(e){receiptStatus(e.message);}};
 function landmarkChanged(){if(['nativeTwin','meshContact','hydraulic'].includes(job?.kind))cancelJob();if(nativeTwin)clearTwin('Landmark reference changed. Build and audit again.');$('twin-landmark-status').textContent='Landmark input changed. Audit paired motion to calculate errors.';sync();}
 $('twin-landmark-json').oninput=landmarkChanged;
 function landmarkTemplate(manufactured){if(!pairedReady())return;const fixed=currentStudy(),landmarks=manufactured?[[0,0,0],[5,4,0],[-4,-4,2]].map((p,i)=>({id:'synthetic_'+(i+1),fixed_ras_mm:p,moving_ras_mm:p.map(v=>.9*v)})):[];if(manufactured&&twinFixtureVolume!==state.volume)return;$('twin-landmark-json').value=JSON.stringify({schema:'pulmosimu.registration-landmarks/1',fixed_ct_sha256:fixed.source.sha256,moving_ct_sha256:movingStudy.source.sha256,classification:manufactured?'manufactured_fixture':'user_supplied',landmarks},null,2);landmarkChanged();}
 $('twin-landmark-template').onclick=()=>landmarkTemplate(false);$('twin-landmark-fixture').onclick=()=>landmarkTemplate(true);
 let annotationPairKey='',annotationDialog=null;
 function pairedReady(){return !!(state.volume&&state.ctSha&&typeof movingStudy!=='undefined'&&movingStudy&&movingVolume&&movingStudy.source.sha256!==state.ctSha);}
 function syncAnnotationPair(){const key=pairedReady()?state.ctSha+':'+movingStudy.source.sha256:'';if(key!==annotationPairKey){annotationPairKey=key;if(annotationDialog?.open)annotationDialog.close();$('twin-landmark-json').value='';$('twin-landmark-status').textContent=key?'Paired CT source ready. Annotate independently, then audit the field.':'Load two distinct CT source volumes.';}}
 $('twin-paired-annotation').onclick=()=>{if(!pairedReady()||job||annotationDialog)return;try{const key=annotationPairKey;annotationDialog=PulmoPairedAnnotation.open({fixedStudy:currentStudy(),movingStudy,fixedVolume:state.volume,movingVolume,prior:$('twin-landmark-json').value||'',stillCurrent:()=>key===annotationPairKey&&pairedReady(),onCommit:manifest=>{$('twin-landmark-json').value=manifest.landmarks.length?JSON.stringify(manifest,null,2):'';landmarkChanged();$('twin-landmark-status').textContent=manifest.landmarks.length+' independent user-supplied pairs saved to local session. Export before replacing CT; audit paired motion when field ready.';},onClose:()=>{annotationDialog=null;}});}catch(e){$('twin-landmark-status').textContent=e.message+' · To start a new user-supplied set from manufactured data, explicitly prepare an empty landmark JSON template.';}};
 $('twin-landmark-export').onclick=()=>{try{if(!pairedReady())return;const text=$('twin-landmark-json').value||'',f=PulmoPairedAnnotation.frame(currentStudy()),m=PulmoPairedAnnotation.frame(movingStudy),pairs=PulmoPairedAnnotation.importPairs(f,m,text);if(!pairs.length)throw Error('No user-supplied landmark pairs');download([JSON.stringify(PulmoPairedAnnotation.manifest(f,m,pairs),null,2)+'\n'],'PulmoSIMU_landmarks_'+f.sha.slice(0,8)+'_'+m.sha.slice(0,8)+'.json','application/json');}catch(e){$('twin-landmark-status').textContent=e.message;}};
 function hydraulicBranches(){return (hydraulicAudit?.entries||[]).flatMap(e=>e.branches.map(b=>({structure:e.structure,b})));}
 function hydraulicSelection(){const v=$('twin-hydraulic-branch').value;return v===''?null:hydraulicBranches()[Number(v)]??null;}
 function hydraulicDetail(){const selected=$('twin-hydraulic-branch').value===''?null:hydraulicSelection(),station=$('twin-hydraulic-station');station.replaceChildren();const blank=document.createElement('option');blank.value='';blank.textContent='Select section station';station.append(blank);if(!selected){$('twin-hydraulic-detail').textContent='';return;}const b=selected.b;for(let i=0;i<b.stations.length;i++){const o=document.createElement('option');o.value=String(i);o.textContent=Math.round(100*b.stations[i].fraction)+'% · '+b.stations[i].status;station.append(o);}const num=x=>Number.isFinite(x)?x.toFixed(3):'—';$('twin-hydraulic-detail').textContent=selected.structure+' · branch '+b.id+' · '+b.status+'\nLength '+num(b.centerline_length_mm)+' mm'+(b.reason?' · '+b.reason:'')+'\n'+b.stations.map(x=>Math.round(x.fraction*100)+'% · area '+num(x.area_mm2)+' mm² · eq. radius '+num(x.area_equivalent_radius_mm)+' mm · sensitivity '+(Number.isFinite(x.coarse_fine_relative_difference)?(100*x.coarse_fine_relative_difference).toFixed(1)+'%':'—')+' · '+(x.flags?.length?x.flags.join(', '):x.status)).join('\n')+(b.interior_geometric_integral_mm_neg3?'\nInterior geometry integral (20–80%) '+num(b.interior_geometric_integral_mm_neg3)+' mm⁻³; not resistance.':'');}
 function clearHydraulic(message='Build a native preview with an aligned tubular graph first.',retainPages=false){if(sectionDialog?.open)sectionDialog.close();sectionDialog=null;sectionBusy=false;$('twin-section-status').textContent='';if(!retainPages){hydraulicPages.clear();hydraulicCoverage=null;$('twin-hydraulic-coverage').textContent='Page mode reviews eligible graph edges in batches; retain individual receipts.';}hydraulicAudit=null;$('twin-hydraulic-report').textContent=message;const select=$('twin-hydraulic-branch');select.replaceChildren();const o=document.createElement('option');o.value='';o.textContent='No selected branch';select.append(o);$('twin-hydraulic-detail').textContent='';$('twin-hydraulic-station').replaceChildren();receiptStatus('');}
 $('twin-hydraulic-branch').onchange=()=>{hydraulicDetail();sync();};$('twin-hydraulic-station').onchange=sync;
 $('twin-hydraulic-center').onclick=()=>{const row=hydraulicSelection(),value=$('twin-hydraulic-station').value;if(!row||value===''||!nativeTwin)return;const q=row.b.stations[Number(value)]?.center_ras_mm;if(!q)return;const sp=currentStudy().spatial.ras_mm_to_voxel,p=sp.slice(0,3).map(r=>Math.round(r[0]*q[0]+r[1]*q[1]+r[2]*q[2]+r[3]));if(p.every((v,k)=>v>=0&&v<state.volume.dims[k])){state.cross=p;renderSlices();}};
 function hydraulicRun(pageStart=null){if(!nativeTwin||job||targetBusy||stroke||vertices.length||firstContour||revBusy||bundlePlan||nativeTwin.report.reconstruction_stride!==1)return;try{const current=nativeTwin,labels=segLabels.list().filter(l=>PulmoSegGraph.kinds.includes(l.structure)).map(l=>({structure:l.structure,baseSha:l.digest,version:l.version(),mask:l.packedMask(),graph:currentGraph(l)?.result||null}));clearHydraulic('Measuring fixed CT lumen sections locally…',pageStart!==null);launch('hydraulic',{preview:current.report,labels,pageStart},labels.map(l=>l.mask.buffer),result=>{if(nativeTwin!==current)return;hydraulicAudit=result;if(result.page){const q=result.page;if(q.complete_for_requested_page&&hydraulicPages.size<512||hydraulicPages.has(q.start_edge)){if(q.complete_for_requested_page)hydraulicPages.set(q.start_edge,result);else hydraulicPages.delete(q.start_edge);}void updateHydraulicCoverage(current,result);}const rows=hydraulicBranches(),measured=rows.filter(x=>x.b.measured_stations>0).length;$('twin-hydraulic-report').textContent=(result.page?'Page '+(result.page.start_edge+1)+'–'+result.page.end_edge_exclusive+' / '+result.page.total_eligible_edges+' eligible edges\n':'')+result.status+' · '+result.edges_reviewed+' edges reviewed · '+measured+' with measured stations\n'+result.stations_attempted+' stations attempted · '+result.grid_samples.toLocaleString()+' grid samples\n'+result.entries.map(e=>e.structure+' · '+e.status+(e.reason?' · '+e.reason:'')).join('\n')+'\nFixed CT geometry only. Physiology WITHHELD.';rows.forEach((r,i)=>{const o=document.createElement('option');o.value=String(i);o.textContent=r.structure+' · branch '+r.b.id+' · '+r.b.status;$('twin-hydraulic-branch').append(o);});advancedStatus().textContent='Hydraulic geometry review complete.';sync();},message=>{clearHydraulic(message,pageStart!==null);advancedStatus().textContent=message;sync();});}catch(e){clearHydraulic(e.message,pageStart!==null);sync();}}
 async function updateHydraulicCoverage(current,result){hydraulicCoverage=null;try{const pages=[...hydraulicPages.values()];if(!pages.length)throw Error('No complete page receipts retained');const index=await PulmoHydraulicGeometry.coverage(pages);if(nativeTwin!==current||hydraulicAudit!==result)return;hydraulicCoverage=index;$('twin-hydraulic-coverage').textContent=index.covered_edges+' / '+index.total_eligible_edges+' eligible edges attempted across '+index.pages.length+' retained pages · '+index.status+'\nCoverage is not anatomical completeness or measurement validation. '+(pages.length===512?'512-page index limit reached; export additional receipts separately.':'Keep each page receipt.');}catch(e){if(nativeTwin===current&&hydraulicAudit===result)$('twin-hydraulic-coverage').textContent=e.message;}sync();}
 $('twin-hydraulic-run').onclick=()=>hydraulicRun();$('twin-hydraulic-first').onclick=()=>hydraulicRun(0);$('twin-hydraulic-prev').onclick=()=>{const p=hydraulicAudit?.page?.prior_edge;if(p!=null)hydraulicRun(p);};$('twin-hydraulic-next').onclick=()=>{const p=hydraulicAudit?.page?.next_edge;if(p!=null)hydraulicRun(p);};$('twin-hydraulic-index').onclick=()=>{if(hydraulicCoverage)download([JSON.stringify(hydraulicCoverage,null,2)+'\n'],'PulmoSIMU_hydraulic_coverage_'+hydraulicCoverage.coverage_sha256.slice(0,12)+'.json','application/json');};
 $('twin-hydraulic-inspect').onclick=async()=>{const row=hydraulicSelection(),v=$('twin-hydraulic-station').value,current=nativeTwin,report=hydraulicAudit,volume=state.volume,study=currentStudy();if(!row||v===''||!current||!report||job||sectionBusy||!study)return;const l=segLabels.get(row.structure);if(!l)return;sectionBusy=true;sync();$('twin-section-status').textContent='Recalculating the exact audited plane…';const stillCurrent=()=>nativeTwin===current&&hydraulicAudit===report&&state.volume===volume;try{const result=await PulmoHydraulicGeometry.inspect({preview:current.report,audit:report,label:{structure:l.structure,baseSha:l.digest,version:l.version(),mask:l.packedMask()},branchId:row.b.id,stationIndex:Number(v)});if(!stillCurrent())return;sectionDialog=PulmoSectionInspector.open({result,volume,study,stillCurrent,onClose:()=>{sectionDialog=null;}});$('twin-section-status').textContent='Audited section reproduced from the current fixed CT.';}catch(e){if(stillCurrent())$('twin-section-status').textContent='Section withheld: '+e.message;}finally{sectionBusy=false;sync();}};
 $('twin-hydraulic-export').onclick=()=>{if(hydraulicAudit)download([JSON.stringify(hydraulicAudit,null,2)+'\n'],'PulmoSIMU_hydraulic_geometry_'+hydraulicAudit.audit_sha256.slice(0,12)+'.json','application/json');};

 function clearContact(message='Build and audit mesh contacts for the current preview.'){meshContact=null;contactHighlight=null;$('twin-contact-report').textContent=message;$('twin-contact-detail').textContent='';const list=$('twin-contact-finding');list.replaceChildren();const blank=document.createElement('option');blank.value='';blank.textContent='No selected finding';list.append(blank);receiptStatus('');}
 function contactText(r){const self=r.comparisons.filter(x=>x.kind==='SELF'),cross=r.comparisons.filter(x=>x.kind==='CROSS_LABEL'),count=rows=>rows.reduce((s,x)=>s+x.transverse_intersections+x.coplanar_area_overlaps+x.point_or_edge_contacts+x.ambiguous_numerical,0);return r.status+' · '+r.completed_phases.length+'/'+r.requested_phases.length+' phases complete\n'+r.triangle_count.toLocaleString()+' triangles · '+r.narrow_tests.toLocaleString()+' triangle pairs tested\nSelf findings: '+count(self)+' · cross-label findings: '+count(cross)+'\n'+r.expected_topological_contacts.toLocaleString()+' expected shared-index contacts excluded\n'+r.comparisons.filter(x=>x.status!=='NO_NONTOPOLOGICAL_CONTACTS_DETECTED').slice(0,18).map(x=>Math.round(x.phase*100)+'% '+x.a+' / '+x.b+' · '+x.transverse_intersections+' crossings, '+x.coplanar_area_overlaps+' overlaps, '+x.point_or_edge_contacts+' contacts, '+x.ambiguous_numerical+' ambiguous'+(x.status==='INCOMPLETE_BUDGET'?' (incomplete)':'')).join('\n')+'\n'+(r.geometry_complete_for_loaded_labels?'All loaded candidate surfaces included.':'Partial geometry; missing/failed labels excluded.')+' Sampled configurations only; cross-label boundaries can be intentional. Physiology WITHHELD.';}
 $('twin-contact-mode').onchange=()=>{clearContact('Contact scope changed; run a new audit.');sync();drawTwin();};
 $('twin-contact-run').onclick=()=>{if(!nativeTwin||!nativeTwin.objects.length||job||targetBusy||stroke||vertices.length||firstContour||revBusy||bundlePlan)return;try{stopTwin();const current=nativeTwin,objects=current.objects.map(o=>({structure:o.structure,vertices:o.vertices.slice(),triangles:o.triangles.slice(),...(o.delta?{delta:o.delta.slice()}: {})})),transfers=objects.flatMap(o=>[o.vertices.buffer,o.triangles.buffer,...(o.delta?[o.delta.buffer]:[])]),scope=$('twin-contact-mode').value;clearContact('Auditing triangle contacts locally…');launch('meshContact',{preview:current.report,objects,mode:scope},transfers,result=>{if(nativeTwin!==current)return;meshContact=result;$('twin-contact-report').textContent=contactText(result);for(let i=0;i<result.witnesses.length;i++){const w=result.witnesses[i],op=document.createElement('option');op.value=String(i);op.textContent=Math.round(w.phase*100)+'% · '+w.a+' / '+w.b+' · '+w.kind; $('twin-contact-finding').append(op);}advancedStatus().textContent='Mesh contact audit finished: '+result.status;sync();drawTwin();},err=>{clearContact('Contact audit incomplete: '+err);advancedStatus().textContent='Mesh contact audit incomplete.';sync();});}catch(e){clearContact(e.message);sync();}};
 $('twin-contact-finding').onchange=()=>{stopTwin();const value=$('twin-contact-finding').value;contactHighlight=value!==''?meshContact?.witnesses[Number(value)]??null:null;if(contactHighlight){$('twin-phase').value=Math.round(contactHighlight.phase*4);for(const c of $('twin-labels').querySelectorAll('input'))if([contactHighlight.a,contactHighlight.b].includes(c.value))c.checked=true;$('twin-contact-detail').textContent=contactHighlight.kind+' · phase '+Math.round(contactHighlight.phase*100)+'% · RAS '+contactHighlight.ras_mm.map(x=>x.toFixed(3)).join(' / ')+' mm\nTriangles '+contactHighlight.triangle_a+' / '+contactHighlight.triangle_b+' · candidate witness in displayed phase, not fixed CT navigation.';}else $('twin-contact-detail').textContent='';drawTwin();};
 $('twin-contact-export').onclick=()=>{if(meshContact)download([JSON.stringify(meshContact,null,2)+'\n'],'PulmoSIMU_mesh_contacts_'+meshContact.audit_sha256.slice(0,12)+'.json','application/json');};
 function verificationText(r){const v=r.verification,a=v.anatomy,f=v.global_field,c=v.continuous_triangles,m=v.moving_mask_agreement,l=v.registration_landmarks??{status:'NOT_PROVIDED'};return 'Geometry: '+r.geometry_kind+'\nLoaded '+a.loaded.length+'/9 labels · '+a.conflict_rules+' conflicting anatomical rules'+(a.missing.length?' · missing '+a.missing.join(', '):'')+'\n'+a.rules.filter(x=>x.conflict_voxels||x.exclusive_face_contacts).map(x=>x.a+' / '+x.b+' · '+x.conflict_voxels+' conflicts'+(x.exclusive_face_contacts!==null?' · '+x.exclusive_face_contacts+' face contacts':'')).join('\n')+'\nField: '+f.status+(Number.isFinite(f.displacement_lipschitz_upper_bound)?' · L ≤ '+f.displacement_lipschitz_upper_bound.toFixed(5):'')+'\nContinuous triangles: '+c.status+(Number.isFinite(c.minimum_reference_normal_projected_area_ratio)?' · min projected area ratio '+c.minimum_reference_normal_projected_area_ratio.toFixed(5):'')+'\nMoving-mask comparison: '+m.status+(m.total_moving_grid_samples?' · '+m.evaluable_samples+'/'+m.total_moving_grid_samples+' evaluable samples, stride '+m.sampling_stride_moving_voxels:'')+'\n'+(m.entries||[]).map(x=>x.structure+' · sampled Dice '+(x.sampled_dice==null?'undefined':x.sampled_dice.toFixed(4))+' · unknown positive '+(x.moving_positive_unknown??'—')).join('\n')+(m.reason?'\n'+m.reason:'')+'\nLandmarks: '+l.status+(l.after?' · '+l.point_count+' pairs · RMS '+l.after.rms_mm.toFixed(3)+' mm':l.reason?' · '+l.reason:'')+'\nMesh contacts: separate A4.1 audit · clinical physiology WITHHELD.';}

 function stopTwin(){clearInterval(twinTimer);twinTimer=0;$('twin-play').textContent='Play audited phases';}
 function clearTwin(message){stopTwin();clearContact();clearHydraulic();nativeTwin=null;twinStamp='';twinVolume=null;twinEpoch=null;$('twin-phase').value=0;$('twin-labels').replaceChildren();$('twin-phase-report').textContent='';$('twin-qa').textContent='';$('twin-receipt-status').textContent='';$('twin-stage-overlay').hidden=true;twinStatus(message);PulmoNativeView.draw($('twin-canvas'),[]);}
 function drawTwin(){
  const o=nativeTwin?.objects||[],r=nativeTwin?.report,accepted=r?.motion.status==='SAMPLED_PREVIEW_ACCEPTED',i=accepted?Number($('twin-phase').value):0,phase=i/4,visible=new Set([...$('twin-labels').querySelectorAll('input:checked')].map(e=>e.value)),options={phase,highlight:contactHighlight?.phase===phase?contactHighlight:null,stride:r?.reconstruction_stride??1,yaw:Number($('twin-yaw').value)*Math.PI/180,pitch:Number($('twin-pitch').value)*Math.PI/180,opacity:Number($('twin-opacity').value),visible,graphs:$('twin-graphs').checked};
  PulmoNativeView.draw($('twin-canvas'),o,options);
  const overlay=$('twin-stage-overlay');overlay.hidden=!o.length||!$('twin-stage').checked||$('task-segmentation').hidden;
  if(!overlay.hidden){const c=$('twin-stage-canvas');if(overlay.clientWidth>20&&overlay.clientHeight>20){c.width=Math.min(1200,Math.round(overlay.clientWidth*1.5));c.height=Math.min(900,Math.round(overlay.clientHeight*1.5));}PulmoNativeView.draw(c,o,options);}
  const row=accepted?r.motion.phase_rows[i]:null;$('twin-phase-report').textContent=row?'Phase '+Math.round(phase*100)+'% (interpolation, not time)\nMinimum sampled Jacobian '+row.minimum_sampled_jacobian.toFixed(5)+' · max displacement '+row.maximum_displacement_mm.toFixed(2)+' mm\n'+row.structures.map(s=>s.structure+' · volume ratio '+s.volume_ratio.toFixed(5)).join('\n'):r?(r.reconstruction_stride===1?'Fixed CT geometry only':'Approximate static '+r.reconstruction_stride+'× occupancy-block review; motion withheld'):'';
 }
 function twinSync(pending){
  syncAnnotationPair();
  if(nativeTwin&&(twinStamp!==twinKey()||twinVolume!==state.volume||(twinEpoch!==null&&twinEpoch!==motionEpoch)))clearTwin('Case, graph or paired field changed. Rebuild and re-audit.');
  const accepted=nativeTwin?.report.motion.status==='SAMPLED_PREVIEW_ACCEPTED',has=!!nativeTwin?.objects.length;
  $('twin-build').disabled=!seg||pending||targetBusy;$('twin-stride').disabled=!seg||pending||targetBusy;$('twin-audit').disabled=!seg||pending||!motion||targetBusy||Number($('twin-stride').value)!==1;$('twin-target-files').disabled=!motion||pending||targetBusy;$('twin-target-clear').disabled=!twinTargets.size||pending||targetBusy;$('twin-target-fixture').hidden=!(twinFixtureVolume&&twinFixtureVolume===state.volume);$('twin-target-fixture').disabled=!motion||pending||targetBusy;$('twin-clear').disabled=!nativeTwin||!!job;$('twin-export').disabled=!nativeTwin||pending;
  for(const id of ['twin-stage','twin-graphs','twin-opacity','twin-yaw','twin-pitch'])$(id).disabled=!has;for(const c of $('twin-labels').querySelectorAll('input'))c.disabled=!has;
  $('twin-phase').disabled=!accepted;$('twin-play').disabled=!accepted||pending;$('twin-contact-mode').disabled=!has||pending;$('twin-contact-run').disabled=!has||pending||targetBusy;$('twin-contact-export').disabled=!meshContact||pending;$('twin-contact-finding').disabled=!meshContact?.witnesses.length||pending;$('twin-evidence-export').disabled=!nativeTwin||pending;$('twin-evidence-text').disabled=!nativeTwin||pending;$('twin-receipt-verify').disabled=!!pending;$('twin-receipt-file').disabled=!!pending;$('twin-landmark-json').disabled=!pairedReady()||pending;$('twin-landmark-template').disabled=!pairedReady()||pending;$('twin-paired-annotation').disabled=!pairedReady()||pending;$('twin-landmark-export').disabled=!pairedReady()||pending||!$('twin-landmark-json').value;$('twin-landmark-fixture').hidden=!(twinFixtureVolume&&twinFixtureVolume===state.volume);$('twin-landmark-fixture').disabled=!motion||pending;
  $('twin-hydraulic-run').disabled=!nativeTwin||nativeTwin.report.reconstruction_stride!==1||!nativeTwin.report.entries.some(e=>e.graph_displayed)||pending||targetBusy;$('twin-hydraulic-export').disabled=!hydraulicAudit||pending;$('twin-hydraulic-branch').disabled=!hydraulicBranches().length||pending;$('twin-hydraulic-station').disabled=$('twin-hydraulic-branch').value===''||pending;$('twin-hydraulic-center').disabled=$('twin-hydraulic-station').value===''||!hydraulicAudit||pending;$('twin-hydraulic-first').disabled=$('twin-hydraulic-run').disabled||sectionBusy;$('twin-hydraulic-prev').disabled=hydraulicAudit?.page?.prior_edge==null||pending||sectionBusy;$('twin-hydraulic-next').disabled=hydraulicAudit?.page?.next_edge==null||pending||sectionBusy;$('twin-hydraulic-index').disabled=!hydraulicCoverage||pending;$('twin-hydraulic-inspect').disabled=$('twin-hydraulic-center').disabled||sectionBusy;
  $('twin-fixture').hidden=!(twinFixtureVolume&&twinFixtureVolume===state.volume);$('twin-fixture').disabled=pending;
  if(!accepted||$('task-segmentation').hidden)stopTwin();
  $('twin-stage-overlay').hidden=!has||!$('twin-stage').checked||$('task-segmentation').hidden;
 }
 function buildTwin(withMotion){
  if(!seg||stroke||vertices.length||firstContour||job||revBusy||bundlePlan||targetBusy)return;
  try{const stride=Number($('twin-stride').value),fixed=currentStudy(),labels=segLabels.list().map(l=>({structure:l.structure,baseSha:l.digest,version:l.version(),mask:l.packedMask(),graph:currentGraph(l)?.result||null})),stamp=twinKey(),volume=state.volume,epoch=withMotion?motionEpoch:null,paired=withMotion?{fixed,moving:movingStudy,manifest:motionManifest,bytes:motionBytes.slice(0),digest:motionDigest}:null,landmarks=withMotion&&$('twin-landmark-json').value.trim()?JSON.parse($('twin-landmark-json').value):null,targets=withMotion&&targetsEpoch===motionEpoch?[...twinTargets.values()].map(t=>({...t,mask:t.mask.slice()})):[],transfers=[...labels.map(l=>l.mask.buffer),...targets.map(t=>t.mask.buffer)];if(paired)transfers.push(paired.bytes);
  clearTwin('Rebuilding '+(stride===1?'native surfaces':'approximate static surfaces')+(withMotion?' and auditing paired phase samples':'')+' locally…');
  launch('nativeTwin',{ctSha:seg.ctSha,dims:seg.dims,affine:fixed.spatial.voxel_to_ras_mm,labels,paired,stride,targets,landmarks},transfers,result=>{
   if(stamp!==twinKey()||volume!==state.volume||epoch!==null&&epoch!==motionEpoch)return clearTwin('Result discarded: source or respiratory field changed.');
   nativeTwin=result;twinStamp=stamp;twinVolume=volume;twinEpoch=epoch;const r=result.report;
   for(const o of result.objects){const l=document.createElement('label'),c=document.createElement('input');c.type='checkbox';c.checked=true;c.value=o.structure;c.onchange=drawTwin;l.append(c,document.createTextNode(' '+o.structure));l.style.color='rgb('+PulmoNativeView.colors[o.structure].join(',')+')';$('twin-labels').append(l);}
   twinStatus('Case '+r.case_revision_sha256.slice(0,16)+' · '+r.geometry_triangle_count.toLocaleString()+' audited triangles\n'+r.entries.map(e=>e.structure+' · '+(e.mesh_candidate_pass?e.triangles+' triangles · '+(e.graph_displayed?'aligned graph':'no displayed graph'):e.error)).join('\n')+'\nMotion '+r.motion.status+(r.motion.sample_count?' · '+r.motion.sample_count.toLocaleString()+' spatial samples × 5 phases':r.motion.reason?' · '+r.motion.reason:'')+'\nPhysiology WITHHELD · clinical validation not established. '+r.findings.join(' '));
   $('twin-qa').textContent=verificationText(r);const lm=r.verification.registration_landmarks;$('twin-landmark-status').textContent=lm?.after?lm.classification+' · '+lm.point_count+' pairs\nBefore RMS '+lm.before.rms_mm.toFixed(3)+' mm · after RMS '+lm.after.rms_mm.toFixed(3)+' mm · maximum '+lm.after.maximum_mm.toFixed(3)+' mm · review required':lm?.reason??'Landmark comparison not provided.';advancedStatus().textContent='Integrated native anatomy audit complete.';sync();drawTwin();
  },message=>{clearTwin(message);advancedStatus().textContent=message;sync();});
  }catch(e){clearTwin(e.message);sync();}
 }
 $('twin-stride').onchange=()=>{clearTwin('Sampling changed. Rebuild candidate geometry.');sync();};$('twin-build').onclick=()=>buildTwin(false);$('twin-audit').onclick=()=>buildTwin(true);$('twin-clear').onclick=()=>{clearTwin('Preview cleared. Masks unchanged.');sync();};
 $('twin-export').onclick=()=>{if(nativeTwin)download([JSON.stringify(nativeTwin.report,null,2)+'\n'],'PulmoSIMU_native_twin_'+nativeTwin.report.preview_sha256.slice(0,12)+'.json','application/json');};
 for(const id of ['twin-stage','twin-graphs','twin-opacity','twin-yaw','twin-pitch','twin-phase'])$(id).oninput=()=>{if(id==='twin-phase')stopTwin();drawTwin();};
 $('twin-play').onclick=()=>{if(twinTimer){stopTwin();return;}if(nativeTwin?.report.motion.status!=='SAMPLED_PREVIEW_ACCEPTED')return;$('twin-play').textContent='Pause audited phases';twinTimer=setInterval(()=>{let i=Number($('twin-phase').value);if(i===4)twinDirection=-1;else if(i===0)twinDirection=1;$('twin-phase').value=i+twinDirection;drawTwin();},550);};
 for(const id of ['twin-stage-canvas','twin-canvas']){const c=$(id);let drag=null;c.style.touchAction='none';c.addEventListener('pointerdown',e=>{if(!nativeTwin)return;drag=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId);});c.addEventListener('pointermove',e=>{if(!drag)return;const y=$('twin-yaw'),p=$('twin-pitch');y.value=((Number(y.value)+(e.clientX-drag[0])*.65+540)%360)-180;p.value=Math.min(80,Math.max(-80,Number(p.value)+(e.clientY-drag[1])*.5));drag=[e.clientX,e.clientY];drawTwin();});c.addEventListener('lostpointercapture',()=>drag=null);}
 window.addEventListener('resize',()=>{if(nativeTwin&&!$('task-segmentation').hidden)drawTwin();});
 function motionChanged(){if(targetsEpoch!==motionEpoch)resetTargets();if(['nativeTwin','meshContact','hydraulic'].includes(job?.kind)){cancelJob();clearTwin('Paired field changed; calculation canceled.');}sync();}
 function sync(){
  if(bound!==seg){if(bundlePlan){bundlePlan=null;bundleStatus('Case restore preview canceled because active label changed.');}cancelJob();clear3D();if(bound)history.set(bound,{undo,redo});bound=seg;stroke=null;({undo,redo}=seg&&history.get(seg)||{undo:[],redo:[]});vertices=[];firstContour=null;exclude=[];mode.value='move';}
  const locked=!!seg?.isLocked(),pending=!!stroke||!!vertices.length||!!firstContour||!!job||revBusy||!!bundlePlan;
  checkSurface();
  const list=$('draft-label');
  const labels=segLabels.list();
  const nextRevisionKey=labels.map(s=>s.ctSha+':'+s.structure+':'+s.digest+':'+s.version()).join('|');
  if(revisionKey!==nextRevisionKey){invalidateCase();if(revComparison){revComparison=false;revStatus('Current draft changed. Compare again.');}revisionKey=nextRevisionKey;$('draft-advanced-status').textContent='Label revision changed. Run consistency checks or rebuild the preview again.';}
  const signature=labels.map(x=>x.structure+(x.isLocked()?' 🔒':'')).join('|');
  if(list.dataset.signature!==signature){list.replaceChildren();for(const x of labels){const o=document.createElement('option');o.value=x.structure;o.textContent=x.structure+(x.isLocked()?' (locked)':'');list.append(o);}list.dataset.signature=signature;}
  list.value=seg?.structure||'';
  for(const control of panel.querySelectorAll('input,select'))control.disabled=!seg||!!stroke||locked||!!job||revBusy||!!bundlePlan;
  list.disabled=pending||!labels.length;
  $('draft-new-label').disabled=!state.volume||pending;
  $('draft-create-label').disabled=!state.volume||pending;
  $('draft-lock').checked=locked;$('draft-lock').disabled=!seg||pending;
  $('draft-nifti').disabled=!seg||pending;$('draft-obj').disabled=!seg||pending;
  $('draft-3d').disabled=!seg;
  $('draft-process').disabled=!seg||locked||pending;
  $('draft-audit').disabled=labels.length<2||pending;
  $('draft-job-cancel').disabled=!job;
  $('draft-surface').disabled=!seg||pending;
  $('draft-hide-surface').disabled=!surfaceData;
  for(const id of ['draft-stride','draft-algorithm','draft-smooth','draft-reduction','draft-displacement'])$(id).disabled=!seg||pending;
  $('draft-compare').disabled=!surfaceData?.result.originalVertices||pending;
  $('draft-report').disabled=!surfaceData||!surfaceData.result.report||pending;
  $('draft-mesh-export').disabled=!surfaceData?.result.report?.refinement_gate_pass||pending;
  $('draft-orbit').disabled=!surfaceData;
  $('draft-apply').disabled=locked||!!job||revBusy||!stroke?.points.size||!!stroke.drag;
  $('draft-cancel').disabled=!stroke&&!vertices.length&&!firstContour;
  $('draft-undo').disabled=locked||pending||!undo.length;
  $('draft-redo').disabled=locked||pending||!redo.length;
  for(const id of ['seg-add','seg-remove','seg-clear'])$(id).disabled=!seg||pending||locked;
  $('seg-export').disabled=!seg||pending;
  $('draft-close-polygon').disabled=!seg||locked||!!stroke||!!job||revBusy||vertices.length<3;
  $('draft-exclude').disabled=!seg||locked||pending||exclude.length>=32;
  $('draft-exclude-clear').disabled=!seg||locked||pending||!exclude.length;
  hint.textContent=stroke?stroke.points.size+' proposed voxels · review before applying':seg?(vertices.length?vertices.length+' contour vertices · close polygon to preview':mode.value==='grow'?'Click an HU seed. Radius bounds growth; '+exclude.length+' exclusion balls.':mode.value==='polygon-interpolate'?(firstContour?'First contour captured at slice '+(firstContour.fixed+1)+'. Scroll in the same plane and trace the second contour.':'Draw first contour, then close to capture it.'):mode.value.startsWith('polygon')?'Click contour vertices on one slice, then close polygon.':'Local draft · drag on a slice, then apply. Save a revision or export before leaving.'):'Load CT and import a matching mask, or create an empty label.';
  if(locked)hint.textContent='Label locked · export or select another label.';
  if(job)hint.textContent='Local calculation in progress · cancel is available.';
  revisionSync(pending,locked);
  graphSync(pending);repairSync(pending,locked);networkSync(pending);bundleSync(pending);twinSync(pending);tileSync(pending);qa57Sync(pending);
 }
 function repaint(){
  if(!raf)raf=requestAnimationFrame(()=>{raf=0;if(state.volume)for(const p of Object.keys(axes))renderSlice(p);});
 }
 function cancel(){if(bundlePlan){bundlePlan=null;bundleStatus('Case restore canceled. Masks unchanged.');}if(stroke?.repairReport)repairStatus('Gap proposal canceled. Mask unchanged.');if(stroke?.revisionId)revStatus('Restore canceled. Current draft unchanged.');stroke=null;vertices=[];firstContour=null;polygonPlane=null;polygonCross=null;sync();repaint();}
 function applyChanges(list,reverse){
  try{if(list.delta)seg.applyDelta(list.delta,seg.version());else seg.transact(list,reverse);return true;}catch(e){hint.textContent=e.message;return false;}
 }
 function finish(){
  clearSurface();stroke=null;updateSegUI('Local correction proposal · unreviewed');sync();renderSlices();
 }
 $('draft-apply').onclick=()=>{
  if(!stroke||stroke.drag||bound!==seg)return;
  const list=stroke.packed?{delta:stroke.packed.delta}: [...stroke.points.values()];
  if(stroke.packed&&stroke.packed.version!==seg.version()){cancel();hint.textContent='Draft changed; reopen patch';return;}
  if(applyChanges(list,false)){const gap=stroke.repairReport;const restored=stroke.revisionId?{id:stroke.revisionId,name:stroke.revisionName}:null;if(restored)revParent.set(seg,restored.id);undo.push(list);while(undo.length>24||undo.length>1&&undo.reduce((sum,x)=>sum+(x.delta?.byteLength||x.length*96),0)>32*1024*1024)undo.shift();redo=[];finish();if(gap){repairAppliedVersion=seg.version();repairStatus('Gap applied as an unreviewed edit. Candidate graph invalidated; Undo available.');}if(restored){revStatus('Restored '+restored.name+' · derived surface and route invalidated. Undo is available.');revComparison=true;}}
 };
 $('draft-cancel').onclick=cancel;
 for(const [id,reverse] of [['draft-undo',true],['draft-redo',false]])$(id).onclick=()=>{
  const from=reverse?undo:redo,to=reverse?redo:undo;
  if(!stroke&&from.length&&applyChanges(from.at(-1),reverse)){to.push(from.pop());finish();}
 };
 for(const id of ['seg-add','seg-remove','seg-clear'])$(id).addEventListener('click',()=>{undo=[];redo=[];sync();},true);
 function propose(rows){
  const points=new Map();for(const [p,old,v] of rows)if(old!==v)points.set(index(p),[p,old,v]);
  if(!points.size){sync();hint.textContent='No changed voxels in proposal.';return;}
  stroke={points,drag:null,volume:state.volume,cross:state.cross.slice()};sync();repaint();
 }
 function proposalFor(points,value=1){propose(points.map(p=>[p,seg.at(p),value]));}
 $('draft-exclude').onclick=()=>{const r=$('draft-radius').valueAsNumber;if(seg&&r>=.25&&r<=25&&exclude.length<32){exclude.push({p:state.cross.slice(),radius:r});sync();}};
 $('draft-exclude-clear').onclick=()=>{exclude=[];sync();};
 $('draft-close-polygon').onclick=()=>{if(vertices.length<3||!polygonPlane||!seg)return;try{
  const a=axes[polygonPlane],c=3-a[0]-a[1],contour={fixed:polygonCross[c],vertices:vertices.slice(),plane:polygonPlane};
  if(mode.value==='polygon-interpolate'){
   if(!firstContour){PulmoSegmentation.polygon(state.volume.dims,vertices,a,contour.fixed);firstContour=contour;vertices=[];polygonPlane=null;sync();repaint();return;}
   if(firstContour.plane!==polygonPlane)throw Error('Both contours must use the same plane');
   const points=PulmoSegmentation.interpolate(state.volume.dims,state.volume.spacing,a,firstContour,contour);firstContour=null;vertices=[];polygonPlane=null;proposalFor(points);
  }else{const points=PulmoSegmentation.polygon(state.volume.dims,vertices,a,contour.fixed);vertices=[];polygonPlane=null;proposalFor(points,mode.value==='polygon-erase'?0:1);}
 }catch(e){hint.textContent=e.message;}};
 $('draft-import').addEventListener('change',async e=>{const file=e.target.files?.[0],original=seg,prior=seg?.version();e.target.value='';if(!file||!original||job||vertices.length||firstContour)return;
  try{if(file.size>46*1024*1024)throw Error('Patch exceeds size limit');const patch=JSON.parse(await file.text());if(seg!==original||stroke||job||revBusy||seg.version()!==prior||seg.isLocked())throw Error('Mask or draft changed');const packed=seg.planRestore(patch);if(!packed.size){hint.textContent='Patch already matches current draft';return;}stroke={points:packed,packed,drag:null,volume:state.volume,cross:state.cross.slice()};sync();repaint();}catch(e){hint.textContent=e.message;}
 });
 mode.onchange=()=>{vertices=[];firstContour=null;polygonPlane=null;sync();repaint();};
 function download(parts,name,type){const url=URL.createObjectURL(new Blob(parts,{type})),a=document.createElement('a');a.href=url;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),1000);}
 $('draft-label').onchange=()=>{if(stroke||vertices.length||firstContour||job)return;const next=segLabels.get($('draft-label').value);if(next){seg=next;segDigest=next.digest;updateSegUI('Active source-linked label · review pending');renderSlices();}};
 $('draft-lock').onchange=()=>{if(seg&&!stroke&&!vertices.length&&!firstContour){seg.setLocked($('draft-lock').checked);sync();}};
 $('draft-create-label').onclick=async()=>{if(stroke||vertices.length||firstContour||job)return;try{
  const study=currentStudy(),kind=$('draft-new-label').value,prior=seg,volume=state.volume;
  if(segLabels.get(kind))throw Error('Label already exists; select it instead');
  const dims=study.source.dimensions,n=dims.reduce((a,b)=>a*b,1);
  if(n>250000000||n+segLabels.list().reduce((a,s)=>a+s.dims.reduce((x,y)=>x*y,1),0)>250000000)throw Error('Label memory budget reached');
  const bytes=new Uint8Array(n),digest=await sha256(bytes.buffer);
  if(state.volume!==volume||seg!==prior||stroke||vertices.length||firstContour||job||revBusy)throw Error('Study or draft changed');
  const manifest={schema:'pulmosimu.mask/1',ct_sha256:study.source.sha256,mask_sha256:digest,dimensions:dims,structure:kind,encoding:'uint8-x-fast-binary',voxel_to_ras_mm:study.spatial.voxel_to_ras_mm};
  seg=segLabels.register(PulmoSegmentation.bind(study,manifest,bytes,digest));segDigest=seg.digest;updateSegUI('Empty manual label · no source anatomy inferred');renderSlices();
 }catch(e){hint.textContent=e.message;}};
 $('draft-nifti').onclick=()=>{try{if(!seg||stroke||vertices.length||firstContour||job)return;download(PulmoSegmentation.niftiMask(seg,currentStudy().spatial.voxel_to_ras_mm),'PulmoSIMU_'+seg.structure+'_DRAFT_'+seg.ctSha.slice(0,12)+'.nii','application/octet-stream');hint.textContent='Unreviewed revised binary mask exported in native RAS geometry.';}catch(e){hint.textContent=e.message;}};
 $('draft-obj').onclick=()=>{try{if(!seg||stroke||vertices.length||firstContour||job)return;download([PulmoSegmentation.surfaceOBJ(seg,currentStudy().spatial.voxel_to_ras_mm)],'PulmoSIMU_'+seg.structure+'_DRAFT_'+seg.ctSha.slice(0,12)+'.obj','text/plain');hint.textContent='Unreviewed exact voxel-cell boundary exported in RAS mm; not smoothed or registered to the display.';}catch(e){hint.textContent=e.message;}};

 const advancedStatus=()=>$('draft-advanced-status');
 function clearPoints(){if(draftCloud){scene?.remove(draftCloud);draftCloud.geometry.dispose();draftCloud.material.dispose();draftCloud=null;}pointKey=null;}
 function clearSurface(){
  if(surfaceMesh){scene?.remove(surfaceMesh);surfaceMesh.geometry.dispose();surfaceMesh.material.dispose();surfaceMesh=null;}
  if(surfaceData){surfaceData=null;$('draft-surface-view').hidden=true;$('draft-stage-overlay').hidden=true;$('draft-mesh-qa').textContent='';}
 }
 function clear3D(){clearPoints();clearSurface();}
 function checkSurface(){if(surfaceData&&(seg!==surfaceData.seg||seg.version()!==surfaceData.version||state.volume!==surfaceData.volume||state.model!==surfaceData.model||state.qa!==surfaceData.qa))clearSurface();}
 function registration(){return !!(state.volume&&state.model&&state.qa&&state.meshSha===state.qa.mesh_sha256&&state.ctSha===state.qa.source_sha256&&state.qa.model_from_ras_mm&&window.PulmoNiftiSource.matchQA(state.volume,state.qa).valid);}
 function update3D(){
  checkSurface();syncGraphStage();
  if(!$('draft-3d').checked||!seg||!scene||!registration()){clearPoints();return;}
  const key=[seg,seg.version(),state.qa,state.model];if(pointKey&&key.every((x,i)=>x===pointKey[i]))return;
  clearPoints();pointKey=key;
  const xyz=[],rgb=[],[w,h]=state.volume.dims,metric=seg.metrics(),stride=Math.max(1,Math.ceil((metric.added+metric.removed)/30000));let j=0;
  for(const {index:i,value:v} of seg.changes()){
   if(j++%stride)continue;
   const p=[i%w,Math.floor(i/w)%h,Math.floor(i/(w*h))],q=window.PulmoNiftiSource.getWorldFromRAS(state.volume.ras(...p),state.qa);
   if(q.every(Number.isFinite)){xyz.push(...q);rgb.push(...(v?[.10,.88,.71]:[1,.26,.40]));}
  }
  if(!xyz.length)return;
  const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.Float32BufferAttribute(xyz,3));geometry.setAttribute('color',new THREE.Float32BufferAttribute(rgb,3));
  draftCloud=new THREE.Points(geometry,new THREE.PointsMaterial({vertexColors:true,size:4,sizeAttenuation:false,depthTest:false}));draftCloud.renderOrder=12;scene.add(draftCloud);
 }
 $('draft-3d').onchange=update3D;
 function cancelJob(){
  if(!job)return;clearTimeout(job.timer);job.worker.terminate();job=null;
 }
 function launch(kind,input,transfers,done,onError=message=>{advancedStatus().textContent=message;}){
  if(job)throw Error('A calculation is already running');
  const original=seg,version=seg.version(),volume=state.volume,model=state.model,qa=state.qa,labels=segLabels.list().map(m=>[m,m.version()]);
  const w=new Worker('./anatomy/segmentation-worker.js?v=DT087A57B43'),finishJob=(message,result)=>{
   if(job?.worker!==w)return;cancelJob();sync();
   if(seg!==original||seg.version()!==version||state.volume!==volume||state.model!==model||state.qa!==qa||labels.length!==segLabels.list().length||labels.some(([m,v])=>segLabels.get(m.structure)!==m||m.version()!==v)){advancedStatus().textContent='Result discarded: study, label or registration changed.';return;}
   if(message){onError(message);return;}try{done(result);}catch(e){onError(e.message);}
  };
  job={kind,worker:w,timer:setTimeout(()=>finishJob('Calculation exceeded 45 seconds. Select a smaller ROI or coarser preview.'),45000)};w.onmessage=e=>finishJob(e.data.error,e.data.result);w.onerror=()=>finishJob('Local segmentation worker unavailable');sync();advancedStatus().textContent='Calculating locally…';try{w.postMessage({kind,input},transfers);}catch(e){finishJob(e.message);}
 }
 $('draft-roi').oninput=repaint;
 function roiOutline(plane){
  if(!seg||!state.volume||$('task-segmentation').hidden)return null;
  try{const r=PulmoSegAdvanced.roi(state.volume.dims,state.volume.spacing,state.cross,$('draft-roi').valueAsNumber),[a,b]=axes[plane],{h}=imageBuffer(plane);
   const x=r.lo[a],width=r.hi[a]-x+1;if(plane==='axial')return [x,r.lo[b],width,r.hi[b]-r.lo[b]+1];
   const map=z=>(1-z/(state.volume.dims[2]-1))*(h-1),top=Math.max(0,map(r.hi[b])-.5),bottom=Math.min(h,map(r.lo[b])+.5);return [x,top,width,bottom-top];
  }catch{return null;}
 }
 $('draft-job-cancel').onclick=()=>{const kind=job?.kind;cancelJob();sync();if(kind==='nativeTwin'){clearTwin('Native twin calculation canceled. Masks unchanged.');sync();}if(kind==='meshContact'){clearContact('Contact audit canceled. Geometry unchanged.');sync();}if(kind==='hydraulic'){clearHydraulic('Hydraulic geometry audit canceled. Masks unchanged.');sync();}if(['integratedQA','integratedQAVerify'].includes(kind)){qa57Clear('Integrated audit canceled. Masks unchanged.');sync();}if(['tilePlan','tilePage','tileBatch'].includes(kind)){tileText('tile-detail','Native tile calculation canceled. Masks unchanged.');tileText('tile-coverage','Canceled; existing retained receipts are not extended.');}if(kind==='network')networkStatus('Network audit canceled. Masks unchanged.');if(kind==='repair')repairStatus('Gap search canceled. Mask unchanged.');if(kind==='topology'||kind==='graph')graphStatus('Graph generation canceled. Mask unchanged.');if(kind==='caseReceipt')caseStatus('Fingerprint canceled. Masks unchanged.');advancedStatus().textContent='Calculation canceled. Mask unchanged.';};
 $('draft-process').onclick=()=>{if(!seg||seg.isLocked()||stroke||vertices.length||firstContour||job)return;try{
  const {dims,spacing}=state.volume,center=state.cross.slice(),half=$('draft-roi').valueAsNumber,operation=$('draft-operation').value,affine=currentStudy().spatial.voxel_to_ras_mm,r=PulmoSegAdvanced.roi(dims,spacing,center,half);
  const mask=seg.packedMask(),transfer=[mask.buffer];let hu=null;
  if(operation.startsWith('threshold-')||operation.startsWith('otsu-')){
   hu=new Float32Array(r.shape.reduce((a,b)=>a*b,1));let k=0;
   for(let z=r.lo[2];z<=r.hi[2];z++)for(let y=r.lo[1];y<=r.hi[1];y++)for(let x=r.lo[0];x<=r.hi[0];x++)hu[k++]=state.volume.voxel(x,y,z);
   transfer.push(hu.buffer);
  }
  launch('operate',{dims,spacing,center,half,operation,affine,radius:$('draft-radius').valueAsNumber,cavityLimit:$('draft-cavity').valueAsNumber,mask,hu,min:$('draft-min').valueAsNumber,max:$('draft-max').valueAsNumber},transfer,result=>{
   const [w,h]=dims,rows=Array.from(result.indices,(i,j)=>[[i%w,Math.floor(i/w)%h,Math.floor(i/(w*h))],seg.atIndex(i),result.values[j]]);
   propose(rows);advancedStatus().textContent=result.detail+' · '+rows.length.toLocaleString()+' proposed changes · Apply proposal to commit.';
  });
 }catch(e){advancedStatus().textContent=e.message;}};
 $('draft-audit').onclick=()=>{if(!seg||stroke||vertices.length||firstContour||job)return;try{
  const labels=segLabels.list().map(s=>({structure:s.structure,mask:s.packedMask()}));
  launch('audit',{dims:seg.dims,labels},labels.map(x=>x.mask.buffer),result=>{
   advancedStatus().textContent=result.compared?(result.conflicts+' of '+result.compared+' available rules have candidate conflicts. No masks changed.\n'+result.results.map(x=>x.a+' / '+x.b+' · '+x.rule+': '+x.voxels.toLocaleString()+' voxels').join('\n')):'No applicable label pairs loaded. Add lobes + lung, or artery + vein. No completeness or clinical assessment.';
  });
 }catch(e){advancedStatus().textContent=e.message;}};
 function drawSurface(){
  if(!surfaceData)return;const {vertices,triangles,view}=selectedMesh(),angle=Number($('draft-orbit').value)*Math.PI/180,ca=Math.cos(angle),sa=Math.sin(angle),lo=[Infinity,Infinity,Infinity],hi=[-Infinity,-Infinity,-Infinity];
  for(let i=0;i<vertices.length;i++) {const a=i%3;lo[a]=Math.min(lo[a],vertices[i]);hi[a]=Math.max(hi[a],vertices[i]);}
  const mid=lo.map((x,i)=>(x+hi[i])/2),extent=Math.max(1,Math.hypot(...hi.map((x,i)=>x-lo[i]))),step=Math.max(1,Math.ceil(triangles.length/3/18000));
  const canvases=[$('draft-surface-canvas')];if(!state.model){const overlay=$('draft-stage-overlay');overlay.hidden=false;const c=$('draft-stage-canvas');if(overlay.clientWidth>20&&overlay.clientHeight>20){c.width=Math.min(1200,overlay.clientWidth*1.5);c.height=Math.min(900,overlay.clientHeight*1.5);}canvases.push(c);}
  for(const cv of canvases){
   const ctx=cv.getContext('2d');if(!ctx)continue;const w=cv.width,h=cv.height,scale=.84*Math.min(w,h)/extent,points=[];
   for(let i=0;i<vertices.length;i+=3){const x=vertices[i]-mid[0],y=vertices[i+1]-mid[1],z=vertices[i+2]-mid[2];points.push([w/2+scale*(ca*x+sa*y),h/2-scale*(z*.95+.31*(-sa*x+ca*y)),scale*(sa*x-ca*y)]);}
   const faces=[];for(let i=0;i<triangles.length;i+=3*step){const q=[points[triangles[i]],points[triangles[i+1]],points[triangles[i+2]]];faces.push({q,z:(q[0][2]+q[1][2]+q[2][2])/3});}
   faces.sort((a,b)=>a.z-b.z);ctx.fillStyle='#151b20';ctx.fillRect(0,0,w,h);
   for(const {q} of faces){const [a,b,c]=q,u=b.map((v,i)=>v-a[i]),v=c.map((v,i)=>v-a[i]),nx=u[1]*v[2]-u[2]*v[1],ny=u[2]*v[0]-u[0]*v[2],nz=u[0]*v[1]-u[1]*v[0],l=Math.hypot(nx,ny,nz)||1,shade=.45+.55*Math.abs((-.35*nx-.43*ny+.83*nz)/l);
    ctx.fillStyle='rgb('+[104,199,186].map(x=>Math.round(x*shade)).join(',')+')';ctx.beginPath();ctx.moveTo(a[0],a[1]);ctx.lineTo(b[0],b[1]);ctx.lineTo(c[0],c[1]);ctx.closePath();ctx.fill();}
   ctx.fillStyle='#dbe4e6';ctx.font=(cv.id==='draft-stage-canvas'?'16':'11')+'px system-ui';ctx.fillText('Native RAS · '+seg.structure+' · '+view+' · '+(step>1?'sampled projection':'surface projection'),12,22);
  }
 }
 let orbitDrag=null;
 $('draft-stage-canvas').addEventListener('pointerdown',e=>{if(!surfaceData)return;orbitDrag={x:e.clientX,angle:Number($('draft-orbit').value)};e.currentTarget.setPointerCapture(e.pointerId)});
 $('draft-stage-canvas').addEventListener('pointermove',e=>{if(!orbitDrag||!surfaceData)return;const angle=orbitDrag.angle+(e.clientX-orbitDrag.x)*.7;$('draft-orbit').value=String((angle+540)%360-180);drawSurface();});
 for(const type of ['pointerup','lostpointercapture','pointercancel'])$('draft-stage-canvas').addEventListener(type,()=>{orbitDrag=null;});
 $('draft-orbit').oninput=drawSurface;
 $('draft-hide-surface').onclick=()=>{clearSurface();sync();advancedStatus().textContent='Draft preview cleared.';};
 function selectedMesh(){
  const r=surfaceData.result,raw=$('draft-compare').value==='raw'&&r.originalVertices;
  return raw?{vertices:r.originalVertices,triangles:r.originalTriangles,view:'before refinement'}:{vertices:r.vertices,triangles:r.triangles,view:'draft output'};
 }
 function renderOverlay(){
  if(surfaceMesh){scene?.remove(surfaceMesh);surfaceMesh.geometry.dispose();surfaceMesh.material.dispose();surfaceMesh=null;}
  if(!surfaceData||!scene||!registration())return 'Native RAS preview only · source GLB registration not verified.';
  const {vertices,triangles}=selectedMesh(),xyz=new Float32Array(vertices.length);
  for(let i=0;i<xyz.length;i+=3){const p=window.PulmoNiftiSource.getWorldFromRAS(Array.from(vertices.subarray(i,i+3)),state.qa);if(!p.every(Number.isFinite))throw Error('Invalid registered preview vertex');xyz.set(p,i);}
  const geometry=new THREE.BufferGeometry();geometry.setAttribute('position',new THREE.BufferAttribute(xyz,3));geometry.setIndex(new THREE.BufferAttribute(triangles,1));geometry.computeVertexNormals();
  surfaceMesh=new THREE.Mesh(geometry,new THREE.MeshStandardMaterial({color:0x42c8b3,transparent:true,opacity:.68,side:THREE.DoubleSide,depthWrite:false}));surfaceMesh.renderOrder=11;scene.add(surfaceMesh);return 'Separate registered draft overlay · exact source transform matched.';
 }
 function meshSummary(report){
  const n=x=>Number(x).toLocaleString(undefined,{maximumFractionDigits:0}),p=x=>x===null?'undefined':Number(x).toFixed(2),r=report,raw=r.raw,f=r.final;
  return (r.refinement_gate_pass?'Local mesh QA passed':'Local mesh QA flagged · export withheld')+' · '+(r.algorithm.startsWith('marching')?'interpolated isosurface':'voxel-cell boundary')+' · '+(r.stride===1?'native lattice':r.stride+'× approximate occupancy blocks')+
  '\nTriangles: '+n(raw.triangles)+' → '+n(f.triangles)+' ('+p(r.reduction_achieved_pct)+'% reduction)' +
  '\nMask volume: '+p(r.mask_volume_mm3/1000)+' mL · surface '+p(raw.signed_volume_mm3/1000)+' → '+p(f.signed_volume_mm3/1000)+' mL' +
  '\nRefinement volume change: '+p(r.refinement_volume_change_pct)+'% · output vs mask: '+p(r.final_vs_mask_volume_pct)+'%' +
  '\nArea: '+p(raw.area_mm2/100)+' → '+p(f.area_mm2/100)+' cm² · components '+raw.connected_components+' → '+f.connected_components+' · Euler '+raw.euler+' → '+f.euler+
  '\nBoundary edges '+f.boundary_edges+' · loops '+f.boundary_loops+' · non-manifold edges/vertices '+f.nonmanifold_edges+'/'+f.nonmanifold_vertices+' · orientation conflicts '+f.orientation_conflicts+
  '\nSmoothing '+r.smoothing_accepted+'/'+r.smoothing_requested+' · displacement ≤ '+p(r.conservative_vertex_displacement_mm)+' mm (limit '+r.displacement_bound_mm+' mm)'+
  '\nReduction: '+r.decimation_status+' · '+r.smoothing_status+
  '\nNative affine round-trip '+r.affine_roundtrip_max_mm.toExponential(2)+' mm. No global self-intersection, spatial-overlap or clinical validation.';
 }
 $('draft-compare').onchange=()=>{try{drawSurface();advancedStatus().textContent=renderOverlay();}catch(e){advancedStatus().textContent=e.message;}};
 $('draft-report').onclick=()=>{checkSurface();if(!surfaceData?.result.report)return;const r=surfaceData.result.report;download([JSON.stringify(r,null,2)+'\n'],'PulmoSIMU_'+seg.structure+'_DRAFT_mesh_QA_'+seg.ctSha.slice(0,12)+'.json','application/json');};
 $('draft-mesh-export').onclick=()=>{checkSurface();if(!surfaceData?.result.report?.refinement_gate_pass)return;try{
  const {vertices,triangles,report:r}=surfaceData.result,parts=['# PulmoSIMU unreviewed output in native RAS mm\n# CT '+seg.ctSha+' base '+seg.digest+' packed mask '+r.packed_mask_sha256+'\n# '+r.algorithm+' stride '+r.stride+'; no clinical or simulation admission\no '+seg.structure+'_DRAFT\n'];
  let chunk='';for(let i=0;i<vertices.length;i+=3){chunk+='v '+vertices[i]+' '+vertices[i+1]+' '+vertices[i+2]+'\n';if(chunk.length>500000){parts.push(chunk);chunk='';}}
  for(let i=0;i<triangles.length;i+=3){chunk+='f '+(triangles[i]+1)+' '+(triangles[i+1]+1)+' '+(triangles[i+2]+1)+'\n';if(chunk.length>500000){parts.push(chunk);chunk='';}}parts.push(chunk);
  download(parts,'PulmoSIMU_'+seg.structure+'_DRAFT_mesh_'+seg.ctSha.slice(0,12)+'.obj','text/plain');advancedStatus().textContent='Exported the output mesh in RAS mm; export its QA report separately. Mask and source GLB unchanged.';
 }catch(e){advancedStatus().textContent=e.message;}};
 $('draft-surface').onclick=()=>{if(!seg||stroke||vertices.length||firstContour||job)return;try{
  const mask=seg.packedMask(),affine=currentStudy().spatial.voxel_to_ras_mm;
  launch('mesh',{dims:seg.dims,mask,affine,stride:Number($('draft-stride').value),algorithm:$('draft-algorithm').value,smoothIterations:Number($('draft-smooth').value),reduction:Number($('draft-reduction').value),maxDisplacement:Number($('draft-displacement').value)},[mask.buffer],result=>{
   clearSurface();result.report={...result.report,source_ct_sha256:seg.ctSha,base_mask_sha256:seg.digest,structure:seg.structure,session_revision:seg.version(),voxel_to_ras_mm:affine,dims:seg.dims,source_glb_sha256:registration()?state.meshSha:null,source_glb_registration_matched:registration(),review:'PENDING'};
   const exactSaved=revRows.find(r=>r.packed_mask_sha256===result.report.packed_mask_sha256);if(exactSaved)result.report.exact_saved_revision_id=exactSaved.id;
   surfaceData={result,seg,version:seg.version(),volume:state.volume,model:state.model,qa:state.qa};$('draft-compare').value='final';$('draft-surface-view').hidden=false;drawSurface();
   $('draft-mesh-qa').textContent=meshSummary(result.report);
   advancedStatus().textContent=renderOverlay();sync();
  });
 }catch(e){advancedStatus().textContent=e.message;}};
 function enabled(){return seg&&!job&&!revBusy&&!bundlePlan&&!seg.isLocked()&&bound===seg&&mode.value!=='move'&&!$('task-segmentation').hidden;}
 function index([x,y,z]){const [w,h]=state.volume.dims;return x+w*(y+h*z);}
 function sample(e,plane,cv){
  const s=stroke;if(!s||s.drag!==e.pointerId||s.plane!==plane)return;
  if(!enabled()||state.volume!==s.volume||state.cross.some((x,i)=>x!==s.cross[i]))return cancel();
  const rect=cv.getBoundingClientRect(),{w,h,position}=imageBuffer(plane);
  const scale=Math.min(rect.width/w,rect.height/h);
  if(!(scale>0))return;
  const x=Math.floor((e.clientX-rect.left-rect.width/2)/scale+w/2);
  const y=Math.floor((e.clientY-rect.top-rect.height/2)/scale+h/2);
  if(x<0||x>=w||y<0||y>=h){s.last=null;return;}
  const next=position(x,y),prev=s.last||next,[a,b]=axes[plane],{spacing:sp,dims}=s.volume;
  const steps=Math.max(1,Math.abs(next[a]-prev[a]),Math.abs(next[b]-prev[b]));
  const ra=Math.floor(s.radius/sp[a]),rb=Math.floor(s.radius/sp[b]);
  if((2*ra+1)*(2*rb+1)*steps>2000000){cancel();hint.textContent='Reduce brush size.';return;}
  for(let n=1;n<=steps;n++){
   const center=next.map((v,i)=>Math.round(prev[i]+(v-prev[i])*n/steps));
   for(let i=-ra;i<=ra;i++)for(let j=-rb;j<=rb;j++){
    if((i*sp[a])**2+(j*sp[b])**2>s.radius**2)continue;
    const p=center.slice();p[a]+=i;p[b]+=j;
    if(p[a]<0||p[a]>=dims[a]||p[b]<0||p[b]>=dims[b])continue;
    if(s.range){const hu=s.volume.voxel(...p);if(!Number.isFinite(hu)||hu<s.lo||hu>s.hi)continue;}
    const old=seg.at(p);
    if(old!==s.value)s.points.set(index(p),[p,old,s.value]);
    if(s.points.size>200000){cancel();hint.textContent='Stroke discarded · per-proposal limit 200,000 voxels.';return;}
   }
  }
  s.last=next;sync();repaint();
 }
 for(const plane of Object.keys(axes)){
  const cv=$('mpr-'+plane);
  cv.addEventListener('pointerdown',e=>{
   if(!enabled()||stroke||e.button!==0||!e.isPrimary)return;
   if(mode.value.startsWith('polygon')||mode.value==='grow'){
    e.preventDefault();
    const rect=cv.getBoundingClientRect(),{w,h,position}=imageBuffer(plane),scale=Math.min(rect.width/w,rect.height/h);
    if(!(scale>0))return;const x=Math.floor((e.clientX-rect.left-rect.width/2)/scale+w/2),y=Math.floor((e.clientY-rect.top-rect.height/2)/scale+h/2);
    if(x<0||x>=w||y<0||y>=h)return;
    const p=position(x,y);
    try{
     if(mode.value==='grow'){proposalFor(PulmoSegmentation.connected(state.volume,p,{lo:$('draft-min').valueAsNumber,hi:$('draft-max').valueAsNumber,radius:$('draft-radius').valueAsNumber,exclude}));}
     else{if(firstContour&&firstContour.plane!==plane)throw Error('Use the same plane as the first contour');if(vertices.length&&(polygonPlane!==plane||state.cross[3-axes[plane][0]-axes[plane][1]]!==polygonCross[3-axes[plane][0]-axes[plane][1]]))throw Error('Finish or cancel contour before changing slice');
      if(vertices.length>=256)throw Error('Contour vertex limit');polygonPlane=plane;polygonCross=state.cross.slice();vertices.push(axes[plane].map(a=>p[a]));sync();repaint();}
    }catch(err){hint.textContent=err.message;}return;
   }
   const radius=$('draft-radius').valueAsNumber,lo=$('draft-min').valueAsNumber,hi=$('draft-max').valueAsNumber,range=mode.value==='range';
   if(!(radius>=.25&&radius<=25)||range&&!(lo<=hi)){hint.textContent='Check radius and HU bounds.';return;}
   e.preventDefault();cv.setPointerCapture(e.pointerId);
   stroke={radius,lo,hi,range,value:mode.value==='erase'?0:1,volume:state.volume,cross:state.cross.slice(),plane,points:new Map(),drag:e.pointerId};
   sample(e,plane,cv);
  });
  cv.addEventListener('pointermove',e=>sample(e,plane,cv));
  cv.addEventListener('pointerup',e=>{
   if(stroke?.drag!==e.pointerId)return;
   sample(e,plane,cv);if(!stroke)return;
   stroke.drag=null;sync();
  });
  cv.addEventListener('lostpointercapture',e=>{if(stroke?.drag===e.pointerId)cancel();});
  cv.addEventListener('wheel',e=>{if(stroke?.drag!=null){e.preventDefault();e.stopImmediatePropagation();}},{capture:true,passive:false});
 }
 new MutationObserver(()=>{if($('task-segmentation').hidden){mode.value='move';const kind=job?.kind;cancelJob();cancel();if(kind==='nativeTwin'){clearTwin('Native twin calculation canceled. Masks unchanged.');sync();}if(kind==='meshContact'){clearContact('Contact audit canceled. Geometry unchanged.');sync();}if(kind==='hydraulic'){clearHydraulic('Hydraulic geometry audit canceled. Masks unchanged.');sync();}if(['integratedQA','integratedQAVerify'].includes(kind)){qa57Clear('Integrated audit canceled. Masks unchanged.');sync();}if(['tilePlan','tilePage','tileBatch'].includes(kind)){tileText('tile-detail','Native tile calculation canceled. Masks unchanged.');tileText('tile-coverage','Canceled; existing retained receipts are not extended.');}if(kind==='network')networkStatus('Network audit canceled. Masks unchanged.');if(kind==='repair')repairStatus('Gap search canceled. Mask unchanged.');if(kind==='topology'||kind==='graph')graphStatus('Graph generation canceled. Mask unchanged.');if(kind==='caseReceipt')caseStatus('Fingerprint canceled. Masks unchanged.');}else{syncGraphStage();drawTwin();}}).observe($('task-segmentation'),{attributes:true,attributeFilter:['hidden']});
 sync();
 return {sync,motionChanged,enabled,update3D,clear3D,roiOutline,drawGraphSlice,hasProposal:()=>!!stroke||!!vertices.length||!!firstContour||!!job||revBusy||!!bundlePlan,preview:()=>stroke&&seg===bound?stroke.points:null,contour:plane=>vertices.length&&polygonPlane===plane&&state.cross[3-axes[plane][0]-axes[plane][1]]===polygonCross[3-axes[plane][0]-axes[plane][1]]?vertices:null};
}
const draftTools=installDraftTools();

let sliceScrollFrame=0;
for(const p of ['axial','coronal','sagittal']){
 const canvas=$('mpr-'+p),axis={axial:2,coronal:1,sagittal:0}[p];
 canvas.addEventListener('click',ev=>{if(!draftTools.enabled())clickSlice(p,ev);});
 canvas.addEventListener('wheel',ev=>{
  if(!state.volume||ev.ctrlKey||ev.metaKey||!ev.deltaY)return;
  ev.preventDefault();
  const value=Math.max(0,Math.min(state.volume.dims[axis]-1,state.cross[axis]+Math.sign(ev.deltaY)));
  if(value===state.cross[axis])return;
  state.cross[axis]=value;
  if(!sliceScrollFrame)sliceScrollFrame=requestAnimationFrame(()=>{sliceScrollFrame=0;renderSlices();});
 },{passive:false});
}
$('slice-axial').addEventListener('input',e=>{if(!state.volume)return;state.cross[2]=Number(e.target.value);renderSlices()});
$('window-preset').addEventListener('change',e=>{state.window=e.target.value;renderSlices()});
$('clip-toggle').addEventListener('change',()=>applyClipping());
$('section-plane').addEventListener('change',()=>applyClipping());
$('surface-opacity').addEventListener('input',()=>applySurfaceOpacity());
$('cross-3d').addEventListener('change',()=>updateMarker());
$('structure-select').addEventListener('change',updateStructureVisibility);
$('structure-qa-file').addEventListener('change',async ev=>{
  const file=ev.target.files?.[0];
  ev.target.value='';
  if(!file)return;
  try{
    const data=JSON.parse(await file.text());
    if(!data?.groups||!data?.CT_SHA256||!data?.structure_findings)
      throw Error('Expected A3.2–A3.4 source-structure QA JSON');
    if(state.qa&&data.CT_SHA256!==state.qa.source_sha256)
      throw Error('Structure-QA CT SHA-256 does not match this source manifest');
    if(data.clinical_segmentation_approval!=='PENDING_INDEPENDENT_REVIEW')
      throw Error('Unknown research structure-QA review status');
    state.structureQA=data;updateResearchGates();
    setMessage('Source masks QA loaded locally; CT-specific bronchoscopy remains gated.','note');
  }catch(err){state.structureQA=null;updateResearchGates();
    setMessage('Source structure QA rejected: '+String(err.message||err),'error');
  }
});

for(const [id,key] of [['metric-a','a'],['metric-b','b']]){
 $(id).addEventListener('click',()=>{
   if(!reviewIdentity())return;
   state.metric[key]=state.cross.slice();
   renderMetricStatus();renderSlices();
   setMessage('CT source distance point '+key.toUpperCase()+' set in exact voxel coordinates.','note');
 });
}
$('metric-clear').addEventListener('click',()=>{
 state.metric={a:null,b:null};renderMetricStatus();renderSlices();
});
$('review-add').addEventListener('click',()=>{
 try{
   const study=reviewIdentity();
   if(!study)throw Error('CT, GLB and manifest must exactly match before marking');
   const mark=window.PulmoCTReview.newMark(study,state.cross.slice(),
     $('review-region').value,$('review-finding').value,$('review-note').value);
   if(state.reviewMarks.some(x=>x.id===mark.id))throw Error('Duplicate review marker ID');
   state.reviewMarks.push(mark);$('review-note').value='';
   renderReviewStatus();renderSlices();
   setMessage('Source-bound review point added. Export JSON to preserve the session.','ok');
 }catch(err){setMessage(String(err.message||err),'error');}
});
$('review-clear').addEventListener('click',()=>{
  resetReview();renderSlices();setMessage('Session review marks cleared. Source data is unchanged.','note');
});
$('review-export').addEventListener('click',()=>{
 try{
   const study=reviewIdentity();
   const bundle=window.PulmoCTReview.exportReview(study,state.reviewMarks);
   const json=new Blob([JSON.stringify(bundle,null,2)+'\n'],{type:'application/json'});
   const href=URL.createObjectURL(json),a=document.createElement('a');
   a.href=href;a.download='PulmoSIMU_CT_Review_'+study.source_sha256.slice(0,12)+'.json';
   document.body.append(a);a.click();a.remove();
   setTimeout(()=>URL.revokeObjectURL(href),500);
   setMessage('Review JSON exported locally. No study CT or GLB data included.','ok');
 }catch(err){setMessage('Review export failed: '+String(err.message||err),'error');}
});
$('review-import').addEventListener('change',async ev=>{
 const file=ev.target.files?.[0];ev.target.value='';
 if(!file)return;
 try{
   if(file.size>512*1024)throw Error('Review JSON exceeds 512 KiB');
   const study=reviewIdentity();
   if(!study)throw Error('Exact matching source is required before import');
   const marks=window.PulmoCTReview.importReview(JSON.parse(await file.text()),study);
   state.reviewMarks=marks;renderReviewStatus();renderSlices();
   setMessage('Manual CT review imported for the matching exact source pair.','ok');
 }catch(err){setMessage('Review import rejected: '+String(err.message||err),'error');}
});

$('reset-view').addEventListener('click',viewReset);
$('source-files').addEventListener('dragover',e=>{e.preventDefault();$('source-files').classList.add('dropping')});
$('source-files').addEventListener('dragleave',()=>$('source-files').classList.remove('dropping'));
$('source-files').addEventListener('drop',async e=>{
  e.preventDefault();$('source-files').classList.remove('dropping');
  for(const file of [...e.dataTransfer.files])await processFile(file);
});
$('offline-help').addEventListener('click',()=>{$('help-dialog').showModal()});
$('help-close').addEventListener('click',()=>$('help-dialog').close());
window.PulmoAnatomyInspector=Object.freeze({get status(){return{
  hasCT:!!state.volume,hasGLB:!!state.model,hasQA:!!state.qa,
  sourceSectionVisible:Boolean(sourceSection?.snapshot().visible),
  sourceSectionMode:sourceSection?.snapshot().visible?'source-voxel-plane':'off',
  sectionPlane:$('section-plane').value,
  sourceMeshesVisible:state.model?(()=>{
    let n=0;state.model.traverse(o=>{if(o.isMesh&&o.visible)n++});return n;
  })():0,
  sourceMaterialClippingActive:originalMaterials.some(m=>m?.clippingPlanes?.length>0),
  sourceMatched:!!(state.volume&&state.qa&&state.ctSha===state.qa.source_sha256&&state.meshSha===state.qa.mesh_sha256&&window.PulmoNiftiSource.matchQA(state.volume,state.qa).valid),
  meshNames:state.meshNames.slice(),cross:state.cross.slice(),
   reviewCount:state.reviewMarks.length,reviewReady:Boolean(reviewIdentity()),
   metricReady:!!(reviewIdentity()&&state.metric.a&&state.metric.b)}}});

function currentStudy(){
 return window.PulmoStudy.build({volume:state.volume,ctSha:state.ctSha,meshSha:state.meshSha,qa:state.qa,qaSha:state.qaSha,meshLoaded:!!state.model,headerMatched:!!(state.volume&&state.qa&&window.PulmoNiftiSource.matchQA(state.volume,state.qa).valid)});
}
function renderStudy(){
 const summary=$('study-summary');if(!summary)return;
 $('study-result').textContent='';
 try{
  const s=currentStudy();$('study-status').textContent=s.surface?'CT + reconstruction matched':'CT frame verified · surface not linked';
  summary.textContent='SHA-256  '+s.source.sha256+'\n'+s.source.dimensions.join(' × ')+' voxels · '+s.spatial.spacing_mm.map(x=>x.toFixed(3)).join(' / ')+' mm\nVoxel ↔ RAS ↔ LPS · roundtrip '+s.spatial.roundtrip_max_vox.toExponential(2)+' voxels\n'+(s.surface?'Exact GLB and reconstruction manifest linked (unreviewed).':'No matched surface attached.')+'\nPatient-specific procedure blocked.';
  $('study-export').disabled=false;$('study-import').disabled=false;
 }catch(e){$('study-status').textContent='Study not ready';summary.textContent=e.message;$('study-export').disabled=true;$('study-import').disabled=true;}
}
$('study-export').addEventListener('click',()=>{
 try{const s=currentStudy(),url=URL.createObjectURL(new Blob([JSON.stringify(s,null,2)+'\n'],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='PulmoSIMU_Study_'+s.source.sha256.slice(0,12)+'.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),500);$('study-result').textContent='Manifest exported locally; no image bytes.';}catch(e){$('study-result').textContent=e.message;}
});
$('study-import').addEventListener('change',async ev=>{
 const f=ev.target.files?.[0];ev.target.value='';if(!f)return;
 try{if(f.size>64*1024)throw Error('Study manifest exceeds 64 KiB');const imported=JSON.parse(await f.text());window.PulmoStudy.verify(imported,currentStudy());$('study-result').textContent='Exact local package match. Clinical review remains pending.';}catch(e){$('study-result').textContent='Rejected: '+e.message;}
});


function updateSegUI(message){
 resetRoute();renderFidelity();
 $('seg-status').textContent=message;
 for(const id of ['seg-add','seg-remove','seg-clear','seg-export'])$(id).disabled=!seg;
 draftTools.sync();
 const m=seg?.metrics();
 $('seg-metrics').textContent=m?seg.structure+' · '+m.edited_voxels.toLocaleString()+' voxels · '+m.volume_ml.toFixed(3)+' mL · +'+m.added+' / −'+m.removed+' proposed edits · agreement to original (Dice): '+(m.dice_to_original===null?'undefined':m.dice_to_original.toFixed(4))+' · not accuracy against ground truth.':'Load CT, then import a matching mask or create an empty manual label.';
}
function resetSegmentation(){segEpoch++;segLabels.clear();seg=null;segManifest=null;segBytes=null;segDigest=null;pendingSegDigest=null;updateSegUI('No mask loaded');}
function trySeg(){
 try{if(!segManifest||!segBytes){updateSegUI('Awaiting manifest and binary mask; active label retained');return;}
  if(draftTools.hasProposal())throw Error('Apply or cancel the current proposal before loading another label');
  const next=segLabels.register(window.PulmoSegmentation.bind(currentStudy(),segManifest,segBytes,pendingSegDigest));
  seg=next;segDigest=seg.digest;segManifest=segBytes=pendingSegDigest=null;
  updateSegUI('Exact source-linked mask · unreviewed');
 }catch(e){updateSegUI('Rejected: '+e.message);}finally{if(state.volume)renderSlices();}
}
$('seg-manifest').addEventListener('change',async ev=>{
 const file=ev.target.files?.[0];ev.target.value='';if(!file)return;
 if(draftTools.hasProposal())return updateSegUI('Apply or cancel the current proposal first');
 const epoch=++segEpoch;segManifest=null;updateSegUI('Reading mask manifest; active label retained');
 try{if(file.size>64*1024)throw Error('Manifest exceeds 64 KiB');const m=JSON.parse(await file.text());if(epoch!==segEpoch)return;segManifest=m;trySeg();}catch(e){if(epoch===segEpoch)updateSegUI('Rejected: '+e.message);}
});
$('seg-mask').addEventListener('change',async ev=>{
 const file=ev.target.files?.[0];ev.target.value='';if(!file)return;
 if(draftTools.hasProposal())return updateSegUI('Apply or cancel the current proposal first');
 const epoch=++segEpoch;segBytes=null;pendingSegDigest=null;updateSegUI('Reading mask; active label retained');
 try{if(!state.volume)throw Error('Load CT first');if(file.size>250000000)throw Error('Mask exceeds local size limit');const bytes=await file.arrayBuffer(),digest=await sha256(bytes);if(epoch!==segEpoch)return;segBytes=new Uint8Array(bytes);pendingSegDigest=digest;trySeg();}catch(e){if(epoch===segEpoch)updateSegUI('Rejected: '+e.message);}
});
for(const [id,value] of [['seg-add',1],['seg-remove',0]])$(id).addEventListener('click',()=>{if(!seg||seg.isLocked()||draftTools.hasProposal())return;try{seg.set(state.cross.slice(),value);updateSegUI('Local correction proposal · unreviewed');renderSlices();}catch(e){updateSegUI(e.message);}});
$('seg-overlay').addEventListener('change',renderSlices);
$('seg-clear').addEventListener('click',()=>{if(seg&&!seg.isLocked()&&!draftTools.hasProposal()){seg.clear();updateSegUI('Original mask restored');renderSlices();}});
$('seg-export').addEventListener('click',()=>{if(!seg)return;const url=URL.createObjectURL(new Blob([JSON.stringify(seg.patch())+'\n'],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='PulmoSIMU_MaskPatch_'+seg.structure+'_'+seg.digest.slice(0,12)+'.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),500);});

function clearCandidate(){
 scheduleScientific();
 route=null;displayedRouteIndex=null;resetIntelligence();resetOptics();invalidateShaft();renderMotion();$('route-step').value=0;$('route-step').max=0;
 for(const id of ['route-prev','route-next','route-step','route-export'])$(id).disabled=true;
 refreshRouteContext();
}
function resetRoute(){
 routeEpoch++;routeGraph=null;routeStart=null;routeTarget=null;clearCandidate();
 for(const id of ['route-root','route-target','route-plan'])$(id).disabled=true;
 $('route-status').textContent='Awaiting unchanged airway mask and skeleton';
 $('route-detail').textContent='No route. Reference simulator remains independent.';
}
function describeRoute(){
 $('route-plan').disabled=routeStart===null||routeTarget===null;
 $('route-detail').textContent='Entry: '+(routeStart?.node??'not set')+' · target: '+(routeTarget?.node??'not set')+'\n'+routeGraph.nodeCount+' skeleton nodes · '+routeGraph.rejectedEdges+' diagonal edges rejected';
}
$('route-graph').addEventListener('change',async ev=>{
 const file=ev.target.files?.[0];ev.target.value='';if(!file)return;resetRoute();const epoch=routeEpoch;
 try{if(file.size>64*1024*1024)throw Error('Skeleton exceeds 64 MiB');const source=JSON.parse(await file.text());if(epoch!==routeEpoch)return;
 routeGraph=window.PulmoAirwayRoute.open(currentStudy(),seg,source);
 $('route-root').disabled=false;$('route-target').disabled=false;$('route-status').textContent='Skeleton bound · unreviewed';describeRoute();
 }catch(e){if(epoch===routeEpoch)$('route-status').textContent='Rejected: '+e.message;}
});
for(const id of ['route-root','route-target'])$(id).addEventListener('click',()=>{
 if(!routeGraph)return;clearCandidate();
 try{const point=routeGraph.nearest(state.cross.slice());if(id==='route-root')routeStart=point;else routeTarget=point;describeRoute();$('route-status').textContent='Snapped to skeleton · '+point.offset_mm.toFixed(2)+' mm from crosshair';}
 catch(e){$('route-status').textContent=e.message;}
});
for(const id of ['route-diameter','route-margin'])$(id).addEventListener('input',()=>{clearCandidate();if(routeGraph)describeRoute();});
$('route-plan').addEventListener('click',()=>{
 if(!routeGraph||!routeStart||!routeTarget)return;clearCandidate();
 try{route=routeGraph.plan(routeStart.node,routeTarget.node,Number($('route-diameter').value),Number($('route-margin').value));refreshIntelligence();invalidateOptics();invalidateShaft();
 $('route-step').max=route.nodes.length-1;for(const id of ['route-prev','route-next','route-step','route-export'])$(id).disabled=false;
 $('route-status').textContent='Geometric candidate · review pending';showRouteFrame(0);
 }catch(e){$('route-status').textContent=e.message;}
});
function refreshRouteContext(){
 const p=scientificView.routePosition(route,Number($('route-step').value),state.cross);
 $('route-prev').disabled=!p||p.index===0;$('route-next').disabled=!p||p.index===p.count-1;
 $('ui-route-center').disabled=!p||p.atCrosshair;
 $('ui-route-position').textContent=p?'Frame '+(p.index+1)+' / '+p.count+' · '+p.distanceMm.toFixed(1)+' mm from entry · '+(p.atCrosshair?'CT centered':'CT off frame'):'No route planned';
}
function showRouteFrame(k){
 if(!route)return;k=Math.max(0,Math.min(route.nodes.length-1,Math.round(k)));if(!Number.isInteger(k))return;
 $('route-step').value=k;if(k!==displayedRouteIndex){displayedRouteIndex=k;invalidateOptics();}
 const p=routeGraph.pose(route,k);state.cross=p.voxel.slice();renderSlices();
 $('route-detail').textContent='Route length '+route.length_mm.toFixed(2)+' mm · conservative radius lower bound '+route.minimum_clearance_lower_bound_mm.toFixed(2)+' mm\nFrame '+(k+1)+' / '+route.nodes.length+' · RAS '+p.position_ras_mm.map(x=>x.toFixed(2)).join(' / ')+' mm\nForward RAS '+p.forward_ras.map(x=>x.toFixed(3)).join(' / ')+'\nCT route rehearsal; explicit source-mask optical preview below. No instrument control.';
}
$('route-prev').addEventListener('click',()=>showRouteFrame(Number($('route-step').value)-1));
$('route-next').addEventListener('click',()=>showRouteFrame(Number($('route-step').value)+1));
$('route-step').addEventListener('input',()=>showRouteFrame(Number($('route-step').value)));
$('ui-route-center').addEventListener('click',()=>showRouteFrame(Number($('route-step').value)));
$('route-export').addEventListener('click',()=>{if(!route)return;const url=URL.createObjectURL(new Blob([JSON.stringify(route,null,2)+'\n'],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='PulmoSIMU_Route_'+route.mask_sha256.slice(0,12)+'.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),500);});

function resetMotion(){
 resetShaftMoving();
 motionEpoch++;movingVolume=null;movingStudy=null;motionManifest=null;motionBytes=null;motionDigest=null;motion=null;
 $('motion-phase').disabled=true;$('motion-phase').value=0;$('motion-value').textContent='0%';$('motion-status').textContent='Awaiting paired CT';
 $('motion-detail').textContent='No mapped point. Original CT and route unchanged.';scheduleScientific();draftTools.motionChanged();
}
function tryMotion(){
 motion=null;$('motion-phase').disabled=true;
 try{if(!movingStudy||!motionManifest||!motionBytes){$('motion-status').textContent='Awaiting expiration CT and field pair';return;}
 motion=window.PulmoRespiratoryField.bind(currentStudy(),movingStudy,motionManifest,motionBytes,motionDigest);
 $('motion-phase').disabled=false;$('motion-status').textContent='Exact field and CT identities · registration unreviewed';
 }catch(e){$('motion-status').textContent='Rejected: '+e.message;}finally{renderMotion();draftTools.motionChanged();}
}
function renderMotion(){
 scheduleScientific();
 if(!motion){$('motion-detail').textContent='No mapped point. Original CT and route unchanged.';return;}
 const phase=Number($('motion-phase').value);$('motion-value').textContent=Math.round(100*phase)+'%';
 try{const p=motion.map(state.volume.ras(...state.cross),phase);
 let text='Mapped RAS '+p.position_ras_mm.map(x=>x.toFixed(2)).join(' / ')+' mm · displacement '+Math.hypot(...p.displacement_mm).toFixed(2)+' mm\nLocal sampled Jacobian '+p.jacobian.toFixed(4);
 if(phase===1&&p.in_moving_volume)text+=' · expiration CT nearest voxel HU '+movingVolume.voxel(...p.moving_voxel).toFixed(1);
 if(!p.in_moving_volume)text+=' · outside expiration volume';
 if(route){try{const q=motion.routeMap(route,phase);text+='\nMapped route '+q.length_mm.toFixed(2)+' mm (reference '+route.length_mm.toFixed(2)+' mm) · min node Jacobian '+q.minimum_sampled_jacobian.toFixed(4)+' · clearance NOT revalidated';}catch(e){text+='\nMapped route rejected: '+e.message;}}
 $('motion-detail').textContent=text+'\nPoint/route review only. No surface or scope deformation.';
 }catch(e){$('motion-detail').textContent='Mapping rejected: '+e.message;}
}
for(const [id,kind] of [['motion-ct','ct'],['motion-manifest','manifest'],['motion-field','field']])$(id).addEventListener('change',async ev=>{
 const file=ev.target.files?.[0];ev.target.value='';if(!file)return;const epoch=++motionEpoch;
 motion=null;draftTools.motionChanged();resetShaftMoving();$('motion-phase').disabled=true;renderMotion();
 if(kind==='ct'){movingStudy=null;movingVolume=null;draftTools.motionChanged();}else if(kind==='manifest')motionManifest=null;else{motionBytes=null;motionDigest=null;}
 $('motion-status').textContent='Reading local '+kind;
 try{
 if(!state.volume)throw Error('Load inspiration CT first');
 if(kind==='ct'){if(file.size>800*1024*1024)throw Error('CT exceeds local budget');const bytes=await file.arrayBuffer(),volume=window.PulmoNiftiSource.readNifti(bytes),ctSha=await sha256(bytes);if(epoch!==motionEpoch)return;movingStudy=window.PulmoStudy.build({volume,ctSha});movingVolume=volume;}
 else if(kind==='manifest'){if(file.size>64*1024)throw Error('Manifest too large');const m=JSON.parse(await file.text());if(epoch!==motionEpoch)return;motionManifest=m;}
 else{if(file.size>120000000)throw Error('Field exceeds local budget');const bytes=await file.arrayBuffer(),digest=await sha256(bytes);if(epoch!==motionEpoch)return;motionBytes=bytes;motionDigest=digest;}
 tryMotion();
 }catch(e){if(epoch===motionEpoch)$('motion-status').textContent='Rejected: '+e.message;}
});
$('motion-phase').addEventListener('input',renderMotion);$('motion-clear').addEventListener('click',resetMotion);

function drawShaft(){
 scheduleScientific();
 const cv=$('shaft-plot'),ctx=cv.getContext('2d');ctx.clearRect(0,0,cv.width,cv.height);
 ctx.font='12px system-ui';ctx.fillStyle='#9ab0bc';
 if(!shaftResult){ctx.fillText('No shaft solution',20,28);return;}
 const p=shaftResult.points_ras_mm,axes=[0,1,2].sort((a,b)=>(Math.max(...p.map(q=>q[b]))-Math.min(...p.map(q=>q[b])))-(Math.max(...p.map(q=>q[a]))-Math.min(...p.map(q=>q[a])))).slice(0,2);
 const lo=axes.map(a=>Math.min(...p.map(q=>q[a]))),hi=axes.map(a=>Math.max(...p.map(q=>q[a]))),scale=Math.min((cv.width-80)/Math.max(1,hi[0]-lo[0]),(cv.height-65)/Math.max(1,hi[1]-lo[1]));
 ctx.fillText('Orthographic RAS projection · '+axes.map(a=>'XYZ'[a]).join(' / ')+' · mm',20,22);
 ctx.strokeStyle='#b3d0d9';ctx.lineWidth=3;ctx.beginPath();p.forEach((q,i)=>{const x=40+(q[axes[0]]-lo[0])*scale,y=cv.height-25-(q[axes[1]]-lo[1])*scale;i?ctx.lineTo(x,y):ctx.moveTo(x,y);});ctx.stroke();
 ctx.fillStyle='#e4b785';for(const q of p){ctx.beginPath();ctx.arc(40+(q[axes[0]]-lo[0])*scale,cv.height-25-(q[axes[1]]-lo[1])*scale,2,0,Math.PI*2);ctx.fill();}
}
function invalidateShaft(){
 invalidateRod();shaftResult=null;$('shaft-export').disabled=true;$('shaft-run').disabled=!route||($('shaft-phase').value==='1'&&(!motion||!shaftMovingSeg));
 $('shaft-status').textContent=route?'Awaiting mechanics calculation':'Awaiting J route';$('shaft-detail').textContent='No mechanics result. Original procedure remains independent.';drawShaft();
}
function resetShaftMoving(){shaftEpoch++;shaftMovingSeg=null;shaftManifest=null;shaftBytes=null;shaftDigest=null;invalidateShaft();}
function bindShaftMoving(){
 shaftMovingSeg=null;invalidateShaft();
 try{if(!movingStudy||!shaftManifest||!shaftBytes)return;const s=window.PulmoSegmentation.bind(movingStudy,shaftManifest,shaftBytes,shaftDigest);if(s.structure!=='airway_lumen')throw Error('Expiration airway lumen required');shaftMovingSeg=s;invalidateShaft();$('shaft-status').textContent='Expiration lumen identity matched · unreviewed';}catch(e){$('shaft-status').textContent=e.message;}
}
for(const [id,kind] of [['shaft-moving-manifest','manifest'],['shaft-moving-mask','mask']])$(id).addEventListener('change',async ev=>{
 const f=ev.target.files?.[0];ev.target.value='';if(!f)return;const epoch=++shaftEpoch;shaftMovingSeg=null;if(kind==='manifest')shaftManifest=null;else{shaftBytes=null;shaftDigest=null;}invalidateShaft();
 try{if(!movingStudy||!motion)throw Error('Load K paired field first');if(kind==='manifest'){if(f.size>65536)throw Error('Manifest too large');const m=JSON.parse(await f.text());if(epoch!==shaftEpoch)return;shaftManifest=m;}else{if(f.size>250000000)throw Error('Mask too large');const b=await f.arrayBuffer(),d=await sha256(b);if(epoch!==shaftEpoch)return;shaftBytes=new Uint8Array(b);shaftDigest=d;}bindShaftMoving();}catch(e){if(epoch===shaftEpoch)$('shaft-status').textContent=e.message;}
});
for(const id of ['shaft-phase','shaft-ei','shaft-stretch','shaft-wall','shaft-friction'])$(id).addEventListener('input',invalidateShaft);
$('shaft-run').addEventListener('click',()=>{
 invalidateShaft();if(!route)return;
 try{shaftResult=window.PulmoShaftMechanics.solve({route,study:currentStudy(),seg,motion,movingStudy,movingSeg:shaftMovingSeg,phase:Number($('shaft-phase').value),EI:Number($('shaft-ei').value),stretch:Number($('shaft-stretch').value),wall:Number($('shaft-wall').value),friction:Number($('shaft-friction').value),iterations:20});
 const r=shaftResult;$('shaft-status').textContent='Research calculation · '+r.termination.replaceAll('_',' ');$('shaft-detail').textContent='Shaft length '+r.shaft_length_mm.toFixed(2)+' mm · max curvature '+r.maximum_curvature_per_mm.toFixed(4)+' /mm\nEnergy '+r.initial_energy_Nmm.toFixed(4)+' → '+r.energy.toFixed(4)+' N·mm (assumed model) · accepted steps '+r.accepted_iterations+'\nNodal overlap '+r.maximum_nodal_overlap_mm.toFixed(3)+' mm · midpoint overlap '+r.maximum_midpoint_overlap_mm.toFixed(3)+' mm · unresolved nodes '+r.unresolved_contact_nodes+'\nAssumed friction diagnostic '+r.assumed_coulomb_sum_N.toFixed(4)+' N; not a measured insertion force. No swept collision or tissue mechanics.';$('shaft-export').disabled=false;drawShaft();
 }catch(e){$('shaft-status').textContent='Calculation rejected: '+e.message;}
});
$('shaft-export').addEventListener('click',()=>{if(!shaftResult)return;const url=URL.createObjectURL(new Blob([JSON.stringify(shaftResult,null,2)+'\n'],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='PulmoSIMU_Shaft_'+shaftResult.active_mask_sha256.slice(0,12)+'.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),500);});

function drawRod(){
 scheduleScientific();
 const cv=$('rod-plot'),c=cv.getContext('2d');c.clearRect(0,0,cv.width,cv.height);c.font='12px system-ui';c.fillStyle='#9ab0bc';
 if(!rodResult){c.fillText('No nonlinear response',20,28);return;}
 const r=rodResult,p=r.points_ras_mm,b=r.baseline_points_ras_mm,all=[...p,...b],span=i=>Math.max(...all.map(q=>q[i]))-Math.min(...all.map(q=>q[i])),axes=[0,1,2].sort((a,b)=>span(b)-span(a)).slice(0,2),lo=axes.map(i=>Math.min(...all.map(q=>q[i]))),scale=Math.min((cv.width-80)/Math.max(1,span(axes[0])),(cv.height-75)/Math.max(1,span(axes[1])));
 c.fillText('RAS '+axes.map(i=>'XYZ'[i]).join('/')+' · mm · baseline / response',20,22);
 function line(points,color,dash){c.strokeStyle=color;c.lineWidth=2;c.setLineDash(dash);c.beginPath();points.forEach((q,i)=>{const x=40+(q[axes[0]]-lo[0])*scale,y=cv.height-28-(q[axes[1]]-lo[1])*scale;i?c.lineTo(x,y):c.moveTo(x,y);});c.stroke();c.setLineDash([]);}
 line(b,'#8398a4',[5,4]);line(p,'#e6c28a',[]);c.fillStyle='#e6c28a';c.fillText('Response · free distal end',20,cv.height-8);
}
function invalidateRod(){
 rodEpoch++;rodResult=null;$('rod-run').disabled=!route||$('shaft-phase').value!=='0';$('rod-export').disabled=true;$('rod-status').textContent=route?'Original source · ready for calculation':'Awaiting J route';$('rod-detail').textContent='No nonlinear solution.';drawRod();
}
for(const id of ['rod-gj','rod-ea','rod-advance','rod-roll'])$(id).addEventListener('input',invalidateRod);
$('rod-run').addEventListener('click',async()=>{
 invalidateRod();if(!route||$('shaft-phase').value!=='0')return;const epoch=rodEpoch,source=route;
 $('rod-run').disabled=true;$('rod-status').textContent='Calculating bounded nonlinear response…';
 try{const digest=await sha256(new TextEncoder().encode(JSON.stringify(source)).buffer);if(epoch!==rodEpoch||source!==route)return;
 const r=window.PulmoNonlinearShaft.solve({route:source,study:currentStudy(),seg,EI:Number($('shaft-ei').value),GJ:Number($('rod-gj').value),EA:Number($('rod-ea').value),wall:Number($('shaft-wall').value),mu:Number($('shaft-friction').value),advanceMm:Number($('rod-advance').value),rollDeg:Number($('rod-roll').value)});
 rodResult={...r,route_sha256:digest};$('rod-status').textContent='Research response · '+r.termination.replaceAll('_',' ');
 $('rod-detail').textContent=['Distal displacement '+r.distal_displacement_magnitude_mm.toFixed(3)+' mm · distal spin '+r.distal_spin_deg.toFixed(2)+'°','Incremental energy '+r.initial_energy_Nmm.toFixed(4)+' → '+r.final_energy_Nmm.toFixed(4)+' N·mm','Free-node residual '+r.maximum_free_node_residual_N.toFixed(4)+' N · twist residual '+r.maximum_free_twist_residual_Nmm.toFixed(4)+' N·mm','Max curvature '+r.maximum_curvature_per_mm.toFixed(4)+' /mm','Node / midpoint overlap '+r.maximum_nodal_overlap_mm.toFixed(3)+' / '+r.maximum_midpoint_overlap_mm.toFixed(3)+' mm · unresolved '+r.unresolved_contact_samples,'Assumed proximal reaction magnitude '+Math.hypot(...r.assumed_proximal_reaction_N).toFixed(4)+' N · torque '+r.assumed_proximal_torque_Nmm.toFixed(4)+' N·mm','No measured force, material feed, full director mechanics or tissue deformation.'].join('\n');
 $('rod-export').disabled=false;drawRod();
 }catch(e){if(epoch===rodEpoch)$('rod-status').textContent='Calculation rejected: '+e.message;}finally{if(epoch===rodEpoch)$('rod-run').disabled=!route||$('shaft-phase').value!=='0';}
});
$('rod-export').addEventListener('click',()=>{if(!rodResult)return;const url=URL.createObjectURL(new Blob([JSON.stringify(rodResult,null,2)+'\n'],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='PulmoSIMU_Nonlinear_'+rodResult.route_sha256.slice(0,12)+'.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),500);});

function invalidateImagingPhysics(){
 physicalOptical=null;acousticFrame=null;$('physics-export').disabled=true;
 for(const [id,status,canvas] of [['phys-render','phys-optical-status','phys-optical'],['ac-render','ac-status','ac-canvas']]){$(id).disabled=!route;$(status).textContent=route?'Ready for source-route calculation':'Awaiting J route';const c=$(canvas);c.getContext('2d').clearRect(0,0,c.width,c.height);}
}
for(const id of ['phys-power','phys-reflect','phys-rough','ac-mode','ac-coupling','ac-freq','ac-range','ac-alpha','ac-z','ac-speed','ac-db','ac-tgc'])$(id).addEventListener('input',invalidateImagingPhysics);
function physicsArgs(){return {study:currentStudy(),seg,route,index:Number($('route-step').value),roll:Number($('optic-roll').value)};}
$('phys-render').addEventListener('click',()=>{if(!route)return;physicalOptical=null;$('physics-export').disabled=!acousticFrame;const c=$('phys-optical');c.getContext('2d').clearRect(0,0,c.width,c.height);try{const r=window.PulmoImagingPhysics.optical({...physicsArgs(),fov:Number($('optic-fov').value),exposure:Number($('optic-exp').value),power:Number($('phys-power').value),reflectance:Number($('phys-reflect').value),roughness:Number($('phys-rough').value)});physicalOptical=r.report;c.getContext('2d').putImageData(new ImageData(r.rgba,r.width,r.height),0,0);$('phys-optical-status').textContent=r.report.counts.WALL+' wall rays · relative optical response · assumed material';$('physics-export').disabled=false;}catch(e){$('phys-optical-status').textContent='Rejected: '+e.message;}});
$('ac-render').addEventListener('click',()=>{if(!route)return;acousticFrame=null;$('physics-export').disabled=!physicalOptical;const c=$('ac-canvas');c.getContext('2d').clearRect(0,0,c.width,c.height);try{const r=window.PulmoImagingPhysics.acoustic({...physicsArgs(),mode:$('ac-mode').value,coupling:$('ac-coupling').value,frequency:Number($('ac-freq').value),rangeMm:Number($('ac-range').value),alpha:Number($('ac-alpha').value),tissueZ:Number($('ac-z').value),tissueSpeed:Number($('ac-speed').value),dynamicDb:Number($('ac-db').value),tgcDb:Number($('ac-tgc').value)});acousticFrame=r.report;c.getContext('2d').putImageData(new ImageData(r.rgba,r.width,r.height),0,0);$('ac-status').textContent=r.report.ray_count+' rays · '+r.report.echo_count+' interface echoes · '+r.report.range_mm+' mm displayed range\n'+r.report.assumptions.coupling+' · 1540 m/s display scale · max relative amplitude '+r.report.max_relative_echo_amplitude.toFixed(4)+'\nNo measured tissue map, refraction or calibrated transducer.';$('physics-export').disabled=false;}catch(e){$('ac-status').textContent='Rejected: '+e.message;}});
$('physics-export').addEventListener('click',async()=>{if(!route||(!physicalOptical&&!acousticFrame))return;const source=route,opt=physicalOptical,ac=acousticFrame;try{const digest=await sha256(new TextEncoder().encode(JSON.stringify(source)).buffer);if(source!==route||opt!==physicalOptical||ac!==acousticFrame)return;const doc={schema:'pulmosimu.imaging-evidence/1',route_sha256:digest,optical:opt,acoustic:ac,review:'PENDING',clinical_navigation_allowed:false};const url=URL.createObjectURL(new Blob([JSON.stringify(doc,null,2)+'\n'],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='PulmoSIMU_Imaging_'+digest.slice(0,12)+'.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),500);}catch(e){$('ac-status').textContent=e.message;}});

function invalidateOptics(){
 invalidateImagingPhysics();cancelIntelSearch();
 opticFrame=null;$('optic-render').disabled=!route;$('optic-compare').disabled=true;
 $('optic-status').textContent=route?'Route frame ready to render':'Awaiting J route';
 $('optic-detail').textContent='No optical frame. Render explicitly after changing route position.';
 const cv=$('optic-canvas');cv.getContext('2d').clearRect(0,0,cv.width,cv.height);
}
function resetOptics(){opticEpoch++;opticRefEpoch++;opticPoints=null;opticReference=null;$('optic-overlay').checked=false;$('optic-overlay').disabled=true;const cv=$('optic-ref-canvas');cv.getContext('2d').clearRect(0,0,cv.width,cv.height);invalidateOptics();}
function drawOptic(){
 if(!opticFrame)return;let data=opticFrame.rgba,info='';
 if(opticPoints&&$('optic-overlay').checked){const o=window.PulmoOptics.overlay(opticFrame,opticPoints);data=o.rgba;info=' · '+o.accepted+' projected points blended near depth hits (experimental)';}
 $('optic-canvas').getContext('2d').putImageData(new ImageData(data,opticFrame.width,opticFrame.height),0,0);
 const c=opticFrame.counts;$('optic-detail').textContent='Frame '+(opticFrame.index+1)+' · '+opticFrame.fov+'° horizontal FOV · '+c.WALL+' wall rays / '+(opticFrame.width*opticFrame.height)+' pixels · '+c.VOLUME_EXIT+' volume exits · '+c.RANGE+' range misses · '+c.BUDGET+' traversal limits'+info+'\nVoxel boundary geometry; assumed diffuse color and illumination. Comparison uses base rendering, not overlay.';
 $('optic-compare').disabled=!opticReference;
}
for(const id of ['optic-fov','optic-roll','optic-exp'])$(id).addEventListener('input',invalidateOptics);
$('optic-render').addEventListener('click',()=>{
 invalidateOptics();if(!route)return;
 try{opticFrame=window.PulmoOptics.render({study:currentStudy(),seg,route,index:Number($('route-step').value),fov:Number($('optic-fov').value),roll:Number($('optic-roll').value),exposure:Number($('optic-exp').value)});
 $('optic-status').textContent='Source-mask image · research only';drawOptic();}catch(e){$('optic-status').textContent='Rendering rejected: '+e.message;}
});
$('optic-points').addEventListener('change',async ev=>{
 const f=ev.target.files?.[0];ev.target.value='';if(!f)return;const epoch=++opticEpoch;opticPoints=null;$('optic-overlay').checked=false;$('optic-overlay').disabled=true;drawOptic();
 try{if(!route||f.size>2*1024*1024)throw Error('Route required; optical JSON limit 2 MiB');const doc=JSON.parse(await f.text());if(epoch!==opticEpoch)return;opticPoints=window.PulmoOptics.splatImport(currentStudy(),seg,doc);$('optic-overlay').disabled=false;$('optic-status').textContent='Optical points loaded · unverified source registration';}
 catch(e){if(epoch===opticEpoch)$('optic-status').textContent='Rejected: '+e.message;}
});
$('optic-overlay').addEventListener('change',drawOptic);
$('optic-reference').addEventListener('change',async ev=>{
 const f=ev.target.files?.[0];ev.target.value='';if(!f)return;const epoch=++opticRefEpoch;opticReference=null;intelReference=null;cancelIntelSearch();refreshIntelligence();$('optic-compare').disabled=true;
 const cv=$('optic-ref-canvas'),ctx=cv.getContext('2d');ctx.clearRect(0,0,cv.width,cv.height);
 try{if(!route||!['image/png','image/jpeg'].includes(f.type)||f.size>10*1024*1024)throw Error('Route and local PNG/JPEG up to 10 MiB required');const digest=await sha256(await f.arrayBuffer());const b=await createImageBitmap(f);try{if(epoch!==opticRefEpoch)return;if(b.width*b.height>16000000)throw Error('Reference pixel budget exceeded');const scale=Math.min(cv.width/b.width,cv.height/b.height),dw=b.width*scale,dh=b.height*scale;ctx.drawImage(b,(cv.width-dw)/2,(cv.height-dh)/2,dw,dh);opticReference=ctx.getImageData(0,0,cv.width,cv.height).data;intelReference={sha256:digest,kind:'still',timestamp_s:null};refreshIntelligence();$('optic-compare').disabled=!opticFrame;$('optic-status').textContent='Local reference loaded · no geometric registration';}finally{b.close();}}
 catch(e){if(epoch===opticRefEpoch)$('optic-status').textContent='Reference rejected: '+e.message;}
});
$('optic-compare').addEventListener('click',()=>{
 if(!opticFrame||!opticReference)return;try{drawOptic();const q=window.PulmoOptics.compare(opticFrame,opticReference);$('optic-detail').textContent+='\nUnregistered comparison: '+q.wall_pixels+' opaque wall pixels · RGB MAE '+q.mae.toFixed(2)+' /255 · RMSE '+q.rmse.toFixed(2)+' · PSNR '+(q.identical?'identical':q.psnr_db.toFixed(2)+' dB')+' · not anatomical or optical validation.';}catch(e){$('optic-status').textContent=e.message;}
});

function refreshIntelligence(){
 $('intel-search').disabled=!route||!opticReference||!intelReference||intelBusy;
 $('intel-report').disabled=!route||intelBusy;$('xr-snapshot-export').disabled=!route||intelBusy;
 $('intel-cancel').disabled=!intelBusy;
}
function cancelIntelSearch(){intelEpoch++;intelBusy=false;intelResult=null;$('intel-status').textContent=route?'Awaiting evidence review':'Awaiting J route';$('intel-detail').textContent='No current optical candidate result. Export current route evidence or rank a reference.';refreshIntelligence();}
function resetIntelligence(){
 cancelIntelSearch();intelReference=null;intelVideoEpoch++;intelVideoSha=null;
 const v=$('intel-player');v.pause();v.removeAttribute('src');v.load();v.hidden=true;if(intelVideoURL)URL.revokeObjectURL(intelVideoURL);intelVideoURL=null;$('intel-capture').disabled=true;refreshIntelligence();
}
$('intel-video').addEventListener('change',async ev=>{
 const f=ev.target.files?.[0];ev.target.value='';if(!f)return;
 const epoch=++intelVideoEpoch;const v=$('intel-player');v.pause();v.removeAttribute('src');v.load();v.hidden=true;
 if(intelVideoURL)URL.revokeObjectURL(intelVideoURL);intelVideoURL=null;intelVideoSha=null;$('intel-capture').disabled=true;
 try{if(!route||!f.type.startsWith('video/')||f.size>100*1024*1024)throw Error('Route and local video up to 100 MiB required');const digest=await sha256(await f.arrayBuffer());if(epoch!==intelVideoEpoch)return;
 intelVideoSha=digest;intelVideoURL=URL.createObjectURL(f);v.src=intelVideoURL;v.hidden=false;$('intel-status').textContent='Pause video and capture a reference frame.';
 }catch(e){if(epoch===intelVideoEpoch)$('intel-status').textContent=e.message;}
});
const player=$('intel-player');
for(const e of ['loadeddata','pause','playing','seeked','seeking','emptied','error'])player.addEventListener(e,()=>{$('intel-capture').disabled=!route||!intelVideoSha||!player.paused||player.seeking||player.readyState<2;});
$('intel-capture').addEventListener('click',()=>{
 if(!route||!intelVideoSha||!player.paused||player.seeking||player.readyState<2)return;
 opticRefEpoch++;cancelIntelSearch();const cv=$('optic-ref-canvas'),ctx=cv.getContext('2d'),scale=Math.min(cv.width/player.videoWidth,cv.height/player.videoHeight),dw=player.videoWidth*scale,dh=player.videoHeight*scale;
 ctx.clearRect(0,0,cv.width,cv.height);ctx.drawImage(player,(cv.width-dw)/2,(cv.height-dh)/2,dw,dh);
 opticReference=ctx.getImageData(0,0,cv.width,cv.height).data;intelReference={sha256:intelVideoSha,kind:'video_frame',timestamp_s:player.currentTime};
 $('optic-compare').disabled=!opticFrame;refreshIntelligence();$('intel-status').textContent='Video frame captured locally; not registered.';
});
$('intel-radius').addEventListener('input',cancelIntelSearch);$('intel-cancel').addEventListener('click',cancelIntelSearch);
$('intel-search').addEventListener('click',async()=>{
 if(!route||!opticReference||!intelReference||intelBusy)return;
 cancelIntelSearch();const epoch=intelEpoch;intelBusy=true;refreshIntelligence();
 try{
 const source=route,study=currentStudy(),mask=seg,ref={...intelReference},U=window.PulmoResearchIntelligence,options={fov:Number($('optic-fov').value),exposure:Number($('optic-exp').value),baseRoll:Number($('optic-roll').value)},search=U.candidates(source.nodes.length,Number($('route-step').value),Number($('intel-radius').value));
 const c=document.createElement('canvas');c.width=64;c.height=48;const ctx=c.getContext('2d');ctx.drawImage($('optic-ref-canvas'),0,0,64,48);const desc=U.descriptor(ctx.getImageData(0,0,64,48).data,64,48),rows=[];
 const routeSha=await sha256(new TextEncoder().encode(JSON.stringify(source)).buffer);
 for(let i=0;i<search.length;i++){
  if(epoch!==intelEpoch)return;const s=search[i],roll=options.baseRoll+s.roll_offset;
  $('intel-status').textContent='Computing candidate '+(i+1)+' / '+search.length;
  const frame=window.PulmoOptics.render({study,seg:mask,route:source,index:s.index,width:64,height:48,fov:options.fov,roll,exposure:options.exposure});
  const q=U.score(desc,U.descriptor(frame.rgba,64,48));if(q)rows.push({index:s.index,roll,...q,wall_fraction:frame.counts.WALL/(64*48)});
  await new Promise(resolve=>setTimeout(resolve,0));
 }
 if(epoch!==intelEpoch)return;const result=U.rank(rows);intelResult={...result,route_sha256:routeSha,reference:ref,options,search_count:search.length,method:'gradient_magnitude_pearson',clinical_navigation_allowed:false};
 $('intel-status').textContent=result.status.replaceAll('_',' ');
 $('intel-detail').textContent='Unverified image similarity · '+search.length+' sampled poses · distinct-node score gap '+(result.score_gap===null?'unavailable':result.score_gap.toFixed(3))+'\n'+result.candidates.map(q=>'Node '+(q.index+1)+' / roll '+q.roll+'° · correlation '+q.correlation.toFixed(3)+' · wall coverage '+Math.round(q.wall_fraction*100)+'%').join('\n')+'\nNo automatic scope movement or estimated position confidence.';
 }catch(e){if(epoch===intelEpoch)$('intel-status').textContent='Search rejected: '+e.message;}
 finally{if(epoch===intelEpoch){intelBusy=false;refreshIntelligence();}}
});
$('intel-report').addEventListener('click',async()=>{
 if(!route||intelBusy)return;const source=route,epoch=intelEpoch;
 try{const digest=await sha256(new TextEncoder().encode(JSON.stringify(source)).buffer);if(epoch!==intelEpoch||source!==route)return;
 const evidence=window.PulmoResearchIntelligence.assess({study:currentStudy(),seg,route:source,shaft:shaftResult,optics:opticFrame,localization:intelResult,routeSha:digest});
 const url=URL.createObjectURL(new Blob([JSON.stringify(evidence,null,2)+'\n'],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='PulmoSIMU_Evidence_'+digest.slice(0,12)+'.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),500);
 $('intel-detail').textContent=evidence.findings.map(x=>x.id+' · '+x.state+' — '+x.basis).join('\n')+'\nEvidence exported locally. Review pending.';
 }catch(e){$('intel-status').textContent=e.message;}
});

$('xr-snapshot-export').addEventListener('click',async()=>{
 if(!route||intelBusy)return;const source=route,epoch=intelEpoch;
 try{const digest=await sha256(new TextEncoder().encode(JSON.stringify(source)).buffer);if(epoch!==intelEpoch||source!==route)return;
 const snapshot=window.PulmoXRResearchSnapshot.build(source,digest,opticFrame,shaftResult);
 const url=URL.createObjectURL(new Blob([JSON.stringify(snapshot)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download='PulmoSIMU_XR_Review_'+digest.slice(0,12)+'.json';document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(url),500);
 $('intel-status').textContent='Local XR snapshot exported · includes optical preview only if rendered. Handle as study-derived data.';
 }catch(e){$('intel-status').textContent=e.message;}
});

// INF05B: only a freshly embedded Source Laboratory can receive a reference package.
// Existing manual import remains unchanged.
function receiveReference(){
 if(new URLSearchParams(location.search).get("referenceEmbed")!=="1"||window.parent===window)return;
 const nonce=location.hash.slice(1),protocol="pulmo.reference/1",origin=location.origin;
 if(!/^[0-9a-f-]{36}$/.test(nonce))return;
 const reply=type=>window.parent.postMessage({protocol,nonce,type},origin);
 const main=document.querySelector("main");main.inert=true;
 const receive=async e=>{
  if(e.origin!==origin||e.source!==window.parent||e.data?.protocol!==protocol||e.data?.nonce!==nonce||e.data?.type!=="package")return;
  window.removeEventListener("message",receive);
  try{
   if(state.volume||state.model||state.qa)throw Error("Fresh viewer required");
   const d=e.data,U=window.PulmoReferencePackage,inventory=U.plan(d.study,d.assets);U.manifest(d.study,inventory,d.manifest);
   const paths=U.pathsFor(inventory,"source"),multi=U.isMulti(inventory),meshPath=multi?"pulmonary.glb":"airway-surface/airway.glb",metaPath=multi?"reconstruction.json":"airway-surface/reconstruction.json";
   if(Object.keys(d.files||{}).length!==paths.length)throw Error("Incomplete source payload");
   for(const path of paths){const blob=d.files[path];if(!(blob instanceof Blob)||blob.size!==inventory[path].bytes||await sha256(await blob.arrayBuffer())!==inventory[path].sha256)throw Error("Viewer asset integrity mismatch");}
   const file=path=>new File([d.files[path]],path.split("/").pop());
   await loadNifti(file("source.nii"));
   if(multi)U.checkSurface(inventory,JSON.parse(await d.files[metaPath].text()));
   await loadModel(file(meshPath));
   await loadManifest(file(metaPath));
   const study=currentStudy();
   if(!study.surface||study.source.sha256!==inventory["source.nii"].sha256||study.surface.sha256!==inventory[meshPath].sha256)throw Error("Source geometry mismatch");
   if(!multi){
   segManifest=JSON.parse(await d.files["airway-mask/mask.json"].text());
   segBytes=new Uint8Array(await d.files["airway-mask/mask.raw"].arrayBuffer());segDigest=inventory["airway-mask/mask.raw"].sha256;
   seg=segLabels.register(window.PulmoSegmentation.bind(study,segManifest,segBytes,segDigest));
   segManifest=segBytes=pendingSegDigest=null;
   updateSegUI("Exact reference airway mask · unreviewed");renderSlices();
   routeGraph=window.PulmoAirwayRoute.open(study,seg,JSON.parse(await d.files["airway-mask/airway-skeleton.json"].text()));
   $("route-root").disabled=false;$("route-target").disabled=false;$("route-status").textContent="Skeleton bound · unreviewed";describeRoute();
   const report=JSON.parse(await d.files["airway-surface/fidelity.json"].text());
   if(!window.PulmoAnatomyFidelity.inspect(report,study,seg).meshLinked)throw Error("Fidelity evidence is not linked to surface");
   fidelityReport=report;renderFidelity();
   }else{const names=state.meshNames;const expected=state.qa.combined_structure_names;if(names.length!==expected.length||new Set(names).size!==expected.length||expected.some(k=>!names.includes(k)))throw Error("Combined scene structure mismatch");}
   $("ct-file-name").textContent="source.nii · reference";
   $("mesh-file-name").textContent=meshPath.split("/").pop()+" · reference";
   $("manifest-file-name").textContent="reconstruction.json · reference";
   document.querySelector(".work-local").textContent="REFERENCE · MEMORY ONLY";
   setMessage("Reference package verified and opened. Anatomical review pending.","ok");
   // Prevent legacy navigation from replacing the embedded laboratory.
   for(const a of document.querySelectorAll("a[href]")){a.target="_blank";a.rel="noopener noreferrer";}
   main.inert=false;reply("loaded");
  }catch(err){setMessage("Reference study rejected: "+String(err.message||err),"error");reply("rejected");}
 };
 window.addEventListener("message",receive);reply("ready");
}

// Explicitly opt-in, local engineering fixture. Never supplied as patient anatomy.
const graphPhantom=new URLSearchParams(location.search).get('seg-graph-phantom')==='1',nativeTwinPhantom=new URLSearchParams(location.search).get('seg-native-twin-phantom')==='1',topologyPhantom=nativeTwinPhantom||new URLSearchParams(location.search).get('seg-topology-phantom')==='1';
if(new URLSearchParams(location.search).get('seg-phantom')==='1'||graphPhantom||topologyPhantom){
 const button=document.createElement('button');button.type='button';button.textContent=nativeTwinPhantom?'Load synthetic native twin test phantom':topologyPhantom?'Load synthetic loop and gap phantom':graphPhantom?'Load synthetic branching graph phantom':'Load synthetic segmentation test phantom';button.id='seg-phantom-load';
 $('welcome-manual').before(button);button.onclick=async()=>{
  button.disabled=true;
  const dims=[40,40,28],n=dims.reduce((a,b)=>a*b,1),buf=new ArrayBuffer(352+2*n),d=new DataView(buf),f=(o,x)=>d.setFloat32(o,x,true),i=(o,x)=>d.setInt16(o,x,true);
  d.setInt32(0,348,true);i(40,3);dims.forEach((v,j)=>i(42+2*j,v));i(48,1);i(50,1);i(52,1);i(54,1);i(70,4);i(72,16);f(76,1);f(80,1);f(84,1);f(88,2);f(108,352);f(112,1);i(254,1);d.setUint8(123,2);
  f(280,1);f(292,-20);f(300,1);f(308,-20);f(320,2);f(324,-28);new Uint8Array(buf,344,4).set([110,43,49,0]);
  for(let z=0;z<dims[2];z++)for(let y=0;y<dims[1];y++)for(let x=0;x<dims[0];x++){
   const a=Math.hypot(x-20,y-20,(z-14)*2),b=Math.hypot(x-30,y-27,(z-14)*2),hu=topologyPhantom?PulmoSegTopology.phantomHU(x,y,z):graphPhantom?PulmoSegGraph.phantomHU(x,y,z):(a<=8||b<=3?-850:50);i(352+2*(x+dims[0]*(y+dims[1]*z)),hu);
  }
  const filename=nativeTwinPhantom?'SYNTHETIC_TWIN_TEST.nii':topologyPhantom?'SYNTHETIC_TOPOLOGY_TEST.nii':graphPhantom?'SYNTHETIC_GRAPH_TEST.nii':'SYNTHETIC_SEGMENTATION_TEST.nii';$('welcome-manual').click();await processFile(new File([buf],filename,{type:'application/octet-stream'}));
  if(state.volume&&$('ct-file-name').textContent===filename){if(nativeTwinPhantom){twinFixtureVolume=state.volume;twinFixtureBytes=buf;draftTools.sync();}$('nav-segmentation').click();if($('ui-layer-scale').checked)$('ui-layer-scale').click();setMessage('Synthetic engineering test phantom · NOT patient anatomy. All operations remain local.','note');}
 };
}
if(nativeTwinPhantom)$('twin-fixture').onclick=async()=>{if(!twinFixtureVolume||state.volume!==twinFixtureVolume)return;try{
 resetMotion();const epoch=motionEpoch,volume=twinFixtureVolume,fixed=currentStudy(),dims=volume.dims,n=dims.reduce((a,b)=>a*b,1),buf=twinFixtureBytes.slice(0),dv=new DataView(buf),bytes=new ArrayBuffer(12*n),field=new DataView(bytes);
 for(let z=0;z<dims[2];z++)for(let y=0;y<dims[1];y++)for(let x=0;x<dims[0];x++){const i=x+dims[0]*(y+dims[1]*z),p=volume.ras(x,y,z),q=p.map(v=>v/.9),v=[Math.round(q[0]+20),Math.round(q[1]+20),Math.round(q[2]/2+14)],hu=v.every((a,k)=>a>=0&&a<dims[k])?volume.voxel(...v):50;dv.setInt16(352+2*i,hu,true);p.forEach((a,k)=>field.setFloat32(12*i+4*k,-.1*a,true));}
 const mv=PulmoNiftiSource.readNifti(buf),ms=PulmoStudy.build({volume:mv,ctSha:await sha256(buf)}),digest=await sha256(bytes);if(epoch!==motionEpoch||state.volume!==volume)return;
 movingVolume=mv;movingStudy=ms;motionBytes=bytes;motionDigest=digest;motionManifest={schema:'pulmosimu.respiratory-field/1',fixed_ct_sha256:fixed.source.sha256,moving_ct_sha256:ms.source.sha256,fixed_phase:'inspiration',moving_phase:'expiration',direction:'fixed_RAS_to_moving_RAS_mm',encoding:'float32le-xyz-interleaved-x-fast',field_sha256:digest,fixed_voxel_to_ras_mm:fixed.spatial.voxel_to_ras_mm,moving_voxel_to_ras_mm:ms.spatial.voxel_to_ras_mm,dimensions:dims,stride:1};tryMotion();$('motion-status').textContent='Synthetic contraction fixture · NOT patient registration';$('twin-status').textContent='Synthetic paired CT and contraction field prepared. Audit paired respiratory motion.';
 }catch(e){$('twin-status').textContent='Synthetic fixture rejected: '+e.message;}};
applyQa();renderReviewStatus();try{start3d();}catch(e){setMessage('WebGL unavailable; CT and native RAS draft previews remain available.','note');}receiveReference();
})();